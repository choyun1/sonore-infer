"""The Model value (design model-library K2, K10 (A)): what it builds, how it is changed and
described, and that every field has a row in methods.md's Options table."""

import dataclasses
import json
import re
from dataclasses import fields
from pathlib import Path

import pytest
import torch

from sonore_infer import provenance
from sonore_infer.cochleagram import Cochleagram, FFTCochleagram
from sonore_infer.correlogram import Correlogram, WithCorrelogram
from sonore_infer.hearing import dominance_sigma
from sonore_infer.model import Model
from sonore_infer.priors import PRIORS, log_prior_structure
from sonore_infer.scene import Harmonic, NoiseSource, Scene, SceneTiming, Whistle

METHODS = Path(__file__).parent.parent / "docs" / "methods.md"


def options_rows():
    """The first cell of every row of methods.md's Options table."""
    text = METHODS.read_text(encoding="utf-8")
    table = text.split("### Options", 1)[1].split("\n### ", 1)[0]
    rows = [line for line in table.splitlines() if line.startswith("|")][2:]  # past the header
    return {re.split(r"\s*\|\s*", row.strip())[1] for row in rows}


def test_default_builds_what_the_tools_built_before():
    model = Model.default()
    assert model.observation() == FFTCochleagram()
    assert model.likelihood_sd(model.observation()) == 10.0
    assert model.harmonic_source("h0", 5) == Harmonic("h0", 5)
    assert model.whistle_source("w1", n_events=3) == Whistle("w1", 3)
    assert model.make_noise_source("n2", n_events=2) == NoiseSource("n2", 2)
    assert model.differences() == []


def test_bass_renders_noise_from_a_frozen_sample():
    """BASS's model scores a noise source by its one fixed sample and infers its kernels (noise-source U4)."""
    source = Model.bass().make_noise_source("n0")
    assert source.render_mode == "frozen" and source.infer_kernel
    with pytest.raises(ValueError, match="noise_source.render"):
        Model.default().changed(noise_source=dict(render="sampled"))


def test_options_build_what_the_flags_built():
    model = Model.default().changed(
        ear=dict(threshold_floor=True),
        noise=dict(sigma_db=8.0, dominance=True),
        sources=dict(frequency_floor_hz=None, infer_kernel=True),
        harmonic=dict(sparse_spectrum=True),
    )
    cochleagram = model.observation()
    assert cochleagram == FFTCochleagram(threshold_floor=True)
    assert torch.equal(model.likelihood_sd(cochleagram), dominance_sigma(cochleagram.cfs, 8.0))
    assert model.harmonic_source("h0", 4, n_events=2) == Harmonic(
        "h0", 4, 2, infer_kernel=True, sparse_spectrum=True, frequency_floor_hz=None
    )
    assert model.whistle_source("w0") == Whistle("w0", infer_kernel=True, frequency_floor_hz=None)
    gammatone = Model.default().changed(ear=dict(filters="gammatone")).observation()
    assert gammatone == Cochleagram() and not isinstance(gammatone, FFTCochleagram)
    calibrated = Model.default().changed(ear=dict(bass_gain=False)).observation()
    assert calibrated == FFTCochleagram(bass_gain=False)


@pytest.mark.parametrize("kind", ["autocorrelation", "yin", "linear"])
def test_correlogram_term(kind):
    model = Model.default().changed(noise=dict(correlogram=kind, sigma_r=4.0))
    observation = model.observation()
    expected = WithCorrelogram(
        FFTCochleagram(),
        Correlogram(
            Cochleagram(), measure="yin" if kind == "yin" else "autocorrelation", rectify=kind != "linear"
        ),
        sigma_r=4.0,
    )
    assert observation == expected
    waveform = torch.zeros(2000, dtype=torch.float64)
    observed = observation(waveform)
    assert torch.equal(model.likelihood_sd(observation, observed, 2000), expected.sigma(observed, 2000))
    with pytest.raises(ValueError):
        model.likelihood_sd(observation)


def test_settings_are_checked():
    with pytest.raises(ValueError):
        Model.default().changed(ear=dict(filters="fourier"))
    with pytest.raises(ValueError):
        Model.default().changed(noise=dict(correlogram="cepstrum"))
    with pytest.raises(ValueError):
        Model.default().changed(noise=dict(correlogram="yin", dominance=True))


def test_changed_sources_and_bass():
    model = Model.default().changed(
        sources=dict(frequency_floor_hz=50.0), whistle=dict(frequency_floor_hz=60.0)
    )
    assert model.harmonic.frequency_floor_hz == 50.0 and model.whistle.frequency_floor_hz == 60.0
    bass = Model.bass()
    assert bass.harmonic.frequency_floor_hz is None and bass.whistle.frequency_floor_hz is None
    assert bass.harmonic.infer_kernel and bass.whistle.infer_kernel
    assert bass.ear == Model.default().ear and bass.noise == Model.default().noise


def test_differences_name_the_options_rows():
    lines = Model.default().changed(ear=dict(threshold_floor=True), noise=dict(sigma_db=5.0)).differences()
    assert lines == [
        "ear.threshold_floor = True (not False); Options row: Threshold floor",
        "noise.sigma_db = 5.0 (not 10.0); Options row: Likelihood SD",
    ]
    assert Model.default().differences(Model.bass())[0].startswith("harmonic.frequency_floor_hz = 30.0")


def test_every_field_has_an_options_row_and_every_row_a_field():
    rows = options_rows()
    named = set()
    for group in fields(Model):
        if group.name == "priors":  # numbers of the prior, not switches (see the next tests)
            continue
        for setting in fields(group.default_factory()):  # type: ignore[misc]
            row = setting.metadata.get("option")
            assert row in rows, f"{group.name}.{setting.name}: no Options row {row!r} in methods.md"
            named.add(row)
    assert named == rows


def test_run_record_holds_the_model():
    model = Model.default().changed(noise=dict(sigma_db=5.0))
    record = provenance.run_record(["tool.py"], model)
    assert record["model"]["noise"]["sigma_db"] == 5.0
    assert json.loads(provenance.run_line(record)[len(provenance.RUN_PREFIX) :])["model"] == model.as_dict()
    assert "model" not in provenance.run_record(["tool.py"])


def test_priors_reach_the_sources_and_the_structure_prior():
    priors = dataclasses.replace(PRIORS, name="test", sources_per_second=2.0, events_geometric_p=0.4)
    model = Model.default().changed(priors=dict(name="test", sources_per_second=2.0, events_geometric_p=0.4))
    assert model.priors == priors
    harmonic, whistle = model.harmonic_source("h0", 5), model.whistle_source("w0", n_events=2)
    assert harmonic.priors is model.priors and whistle.priors is model.priors
    timing = SceneTiming(fs=20_000, total_duration=0.5, ramp=0.01)
    scene = Scene((harmonic, whistle), timing)
    assert scene.priors is model.priors
    assert scene.structure_log_prior() == log_prior_structure(["harmonic", "whistle"], 0.5, [1, 2], 2.0, 0.4)
    assert (
        scene.structure_log_prior()
        != Scene((Harmonic("h0", 5), Whistle("w0", 2)), timing).structure_log_prior()
    )
    with pytest.raises(ValueError):
        Scene((harmonic, Whistle("w0")), timing)
    assert model.differences() == [
        "priors = 'test' (not 'BASS (Tables A.1-A.2)')",
        "  priors.sources_per_second = 2.0 (not 1.0)",
        "  priors.events_geometric_p = 0.4 (not 0.5)",
    ]


def test_priors_change_the_trajectory_and_timing_priors():
    timing = SceneTiming(fs=20_000, total_duration=0.5, ramp=0.01)
    source = Whistle("w0", n_events=2)
    params = source.initial(
        timing, freq=[500.0, 600.0], level_db=60.0, onset=[0.05, 0.3], duration=[0.1, 0.1]
    )
    default = torch.stack(source.log_prior_terms(params, timing))
    for change in (
        dict(event_timing=dataclasses.replace(PRIORS.event_timing, mu=-2.0)),
        dict(whistle_level_trajectory=dataclasses.replace(PRIORS.whistle_level_trajectory, sigma=2.0)),
        dict(f0_trajectory=dataclasses.replace(PRIORS.f0_trajectory, lengthscale=1.0)),
    ):
        changed = dataclasses.replace(source, priors=dataclasses.replace(PRIORS, **change))
        assert not torch.equal(torch.stack(changed.log_prior_terms(params, timing)), default), change


def test_run_record_holds_the_priors():
    record = provenance.run_record(["tool.py"], Model.default())
    assert record["model"]["priors"]["name"] == PRIORS.name
    assert record["model"]["priors"]["event_timing"] == dict(mu=-1.0, lam=0.5, alpha=2.5, beta=1.0)

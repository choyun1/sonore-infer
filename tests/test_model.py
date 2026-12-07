"""The Model value (design model-library K2, K10 (A)): what it builds, how it is changed and
described, and that every field has a row in methods.md's Options table."""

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
from sonore_infer.scene import Harmonic, Whistle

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
    assert model.differences() == []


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

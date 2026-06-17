# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Tests for metrics and the core run/validate/discovery orchestration."""

from __future__ import annotations

import json

import numpy as np
import pytest

from runlab import metrics
from runlab.core import (
    Lab,
    discover_labs,
    run_lab,
    set_seed,
    validate_lab,
    write_outputs,
)
from runlab.manifest import Manifest


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_rmse_zero_and_value():
    ok, val, _ = metrics.rmse([1, 2, 3], [1, 2, 3], 1e-9)
    assert ok and val == 0.0
    ok, val, _ = metrics.rmse([0, 0], [3, 4], 10.0)
    assert ok and pytest.approx(val, rel=1e-6) == np.sqrt(12.5)  # tol 10 > 3.54 -> pass


def test_rmse_known_value():
    ok, val, _ = metrics.rmse([0.0, 0.0], [3.0, 4.0], 100.0)
    assert pytest.approx(val, rel=1e-6) == np.sqrt((9 + 16) / 2)


def test_relative_l2():
    ok, val, _ = metrics.relative_l2([2, 0], [1, 0], 0.5)
    # ||a-b|| = 1, ||b|| = 1 -> 1.0 > 0.5 -> fail
    assert not ok and pytest.approx(val) == 1.0


def test_prediction_parity():
    ok, val, _ = metrics.prediction_parity([1.0, 2.0, 3.0], [1.0, 2.0, 3.05], 0.1)
    assert ok and pytest.approx(val, rel=1e-6) == 0.05


def test_feature_match_pass_and_fail():
    ok, val, detail = metrics.feature_match({"p": 100.0, "a": 10.0}, {"p": 105.0, "a": 10.2}, 0.10)
    assert ok, detail
    ok, val, _ = metrics.feature_match({"p": 100.0}, {"p": 130.0}, 0.10)
    assert not ok and pytest.approx(val, rel=1e-6) == 30.0 / 130.0


def test_feature_match_missing_feature_fails():
    ok, _, _ = metrics.feature_match({"p": 1.0}, {"p": 1.0, "a": 2.0}, 0.10)
    assert not ok


def test_shape_mismatch_is_failure():
    ok, val, _ = metrics.rmse([1, 2], [1, 2, 3], 1.0)
    assert not ok and val == float("inf")


def test_set_seed_determinism():
    set_seed(123)
    a = np.random.rand(5)
    set_seed(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)


# --------------------------------------------------------------------------- #
# A synthetic in-process lab (no heavy deps) for orchestration tests
# --------------------------------------------------------------------------- #
def _make_manifest(metric: str, tmp_path) -> Manifest:
    return Manifest.model_validate(
        {
            "id": "synth",
            "title": "Synthetic",
            "description": "synthetic test lab",
            "model_class": "ode",
            "source": {"citation": "test", "license": "GPL-3.0-or-later"},
            "provenance": "synthetic",
            "inputs": [
                {"name": "gain", "type": "float", "default": 2.0},
                {"name": "seed", "type": "int", "default": 7},
            ],
            "outputs": [{"name": "y", "type": "array"}],
            "validation": {"golden": "golden/golden.json", "metric": metric, "tolerance": 1e-6},
            "environment": {},
            "entrypoint": "adapter:Synth",
        }
    )


class _SynthLab(Lab):
    def load(self) -> None:
        self.loaded = True

    def run(self, inputs):
        gain = float(inputs["gain"])
        t = np.linspace(0, 1, 10)
        y = gain * t
        return {"t": t, "y": y, "features": {"slope": gain, "intercept": 0.0}}


def test_run_lab_coerces_and_seeds(tmp_path):
    m = _make_manifest("rmse", tmp_path)
    lab = _SynthLab(m, tmp_path)
    lab.load()
    out = run_lab(lab, {"gain": "3.0"})
    assert np.allclose(out["y"], 3.0 * np.linspace(0, 1, 10))


def test_validate_array_metric(tmp_path):
    m = _make_manifest("rmse", tmp_path)
    lab = _SynthLab(m, tmp_path)
    lab.load()
    gold = lab.run(lab.manifest.default_inputs())
    (tmp_path / "golden").mkdir()
    (tmp_path / "golden" / "golden.json").write_text(
        json.dumps({"metric": "rmse", "array": gold["y"].tolist()})
    )
    # default validation_payload returns the whole dict; override via outputs["validation"].

    class _SynthValid(_SynthLab):
        def validation_payload(self, outputs):
            return outputs["y"]

    lab2 = _SynthValid(m, tmp_path)
    lab2.load()
    report = validate_lab(lab2)
    assert report.passed, report.detail
    assert report.metric == "rmse"


def test_validate_feature_metric(tmp_path):
    m = _make_manifest("feature_match", tmp_path)

    class _SynthFeat(_SynthLab):
        def validation_payload(self, outputs):
            return outputs["features"]

    lab = _SynthFeat(m, tmp_path)
    lab.load()
    (tmp_path / "golden").mkdir()
    (tmp_path / "golden" / "golden.json").write_text(
        json.dumps({"metric": "feature_match", "features": {"slope": 2.0, "intercept": 0.0}})
    )
    report = validate_lab(lab)
    assert report.passed, report.detail


def test_validate_missing_golden_reports_error(tmp_path):
    m = _make_manifest("rmse", tmp_path)
    lab = _SynthLab(m, tmp_path)
    lab.load()
    report = validate_lab(lab)
    assert not report.passed
    assert report.error and "not found" in report.error


def test_write_outputs(tmp_path):
    m = _make_manifest("rmse", tmp_path)
    lab = _SynthLab(m, tmp_path)
    lab.load()
    out = lab.run(lab.manifest.default_inputs())
    written = write_outputs(tmp_path / "out", lab, lab.manifest.default_inputs(), out)
    assert {"outputs.json", "figure.png", "y.csv"} <= set(written)
    assert (tmp_path / "out" / "outputs.json").exists()
    assert (tmp_path / "out" / "figure.png").exists()
    assert (tmp_path / "out" / "y.csv").exists()
    data = json.loads((tmp_path / "out" / "outputs.json").read_text())
    assert data["lab_id"] == "synth"


# --------------------------------------------------------------------------- #
# Discovery against the real labs/ directory
# --------------------------------------------------------------------------- #
def test_discovers_reference_labs():
    labs = discover_labs()
    expected = {
        "solubility-onnx",
        "repressilator-ode",
        "repressilator-stochastic",
        "indra-pysb-mechanism",
    }
    assert expected.issubset(set(labs)), f"found: {sorted(labs)}"
    for lab_id in expected:
        assert labs[lab_id].ok, labs[lab_id].error

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Tests for the pydantic manifest schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from runlab.manifest import Manifest, Metric, ModelClass, coerce_value, load_manifest


def _valid_manifest_dict() -> dict:
    return {
        "id": "demo-lab",
        "title": "Demo",
        "description": "A demo lab.",
        "model_class": "ode",
        "source": {"citation": "Someone (2020)", "doi": "10.1/x", "license": "MIT"},
        "provenance": "made up for tests",
        "inputs": [
            {"name": "t_end", "type": "float", "default": 10.0},
            {"name": "n", "type": "int", "default": 5},
            {"name": "tags", "type": "list[str]", "default": None},
        ],
        "outputs": [{"name": "y", "type": "array"}],
        "validation": {"golden": "golden/golden.json", "metric": "rmse", "tolerance": 0.1},
        "environment": {
            "conda_lock": "environment/conda-lock.yml",
            "dockerfile": "environment/Dockerfile",
        },
        "entrypoint": "adapter:DemoLab",
    }


def test_valid_manifest_parses():
    m = Manifest.model_validate(_valid_manifest_dict())
    assert m.id == "demo-lab"
    assert m.model_class is ModelClass.ode
    assert m.validation.metric is Metric.rmse
    assert m.validation.tolerance == 0.1


def test_invalid_model_class_rejected():
    d = _valid_manifest_dict()
    d["model_class"] = "quantum"
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


def test_invalid_metric_rejected():
    d = _valid_manifest_dict()
    d["validation"]["metric"] = "made_up_metric"
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


@pytest.mark.parametrize("bad", ["noclassname", "a:b:c", ":Cls", "mod:"])
def test_bad_entrypoint_rejected(bad):
    d = _valid_manifest_dict()
    d["entrypoint"] = bad
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


def test_extra_field_forbidden():
    d = _valid_manifest_dict()
    d["surprise"] = 123
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


def test_negative_tolerance_rejected():
    d = _valid_manifest_dict()
    d["validation"]["tolerance"] = -1.0
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


def test_unknown_input_type_rejected():
    d = _valid_manifest_dict()
    d["inputs"][0]["type"] = "complex128"
    with pytest.raises(ValidationError):
        Manifest.model_validate(d)


def test_default_inputs_and_coercion():
    m = Manifest.model_validate(_valid_manifest_dict())
    assert m.default_inputs() == {"t_end": 10.0, "n": 5, "tags": None}
    merged = m.coerce_inputs({"t_end": "2.5", "n": "7", "tags": "a,b,c"})
    assert merged["t_end"] == 2.5
    assert merged["n"] == 7
    assert merged["tags"] == ["a", "b", "c"]


def test_coerce_unknown_input_raises():
    m = Manifest.model_validate(_valid_manifest_dict())
    with pytest.raises(KeyError):
        m.coerce_inputs({"nope": "1"})


@pytest.mark.parametrize(
    "type_str,raw,expected",
    [
        ("float", "1.5", 1.5),
        ("int", "3", 3),
        ("bool", "true", True),
        ("bool", "0", False),
        ("list[float]", "1,2,3", [1.0, 2.0, 3.0]),
        ("list[int]", "[4, 5]", [4, 5]),
        ("list[str]", "x,y", ["x", "y"]),
        ("float", 2.0, 2.0),  # passthrough non-string
    ],
)
def test_coerce_value(type_str, raw, expected):
    assert coerce_value(type_str, raw) == expected


def test_load_real_manifest(tmp_path):
    import yaml

    p = tmp_path / "manifest.yaml"
    p.write_text(yaml.safe_dump(_valid_manifest_dict()), encoding="utf-8")
    m = load_manifest(p)
    assert m.id == "demo-lab"


def test_load_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "nope.yaml")

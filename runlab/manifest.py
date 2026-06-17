# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Pydantic schema for a RunLab ``manifest.yaml``.

The manifest is the runtime + validation contract for a lab. It declares where
the model came from, the typed inputs/outputs, how to validate a run against the
committed golden output, the pinned environment, and the adapter entrypoint.
The schema is strict (``extra='forbid'``) so typos surface immediately.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelClass(str, Enum):
    """The kind of model a lab packages."""

    ode = "ode"
    stochastic = "stochastic"
    ml = "ml"
    mechanistic = "mechanistic"


class Metric(str, Enum):
    """A validation metric implemented in :mod:`runlab.metrics`."""

    rmse = "rmse"
    relative_l2 = "relative_l2"
    feature_match = "feature_match"
    prediction_parity = "prediction_parity"


class _Strict(BaseModel):
    """Base model that rejects unknown keys."""

    model_config = ConfigDict(extra="forbid")


class Source(_Strict):
    """Where the model and its parameters were published."""

    citation: str
    doi: str | None = None
    url: str | None = None
    license: str

    def short(self) -> str:
        """A compact one-line source string for tables."""
        bits = [self.citation]
        if self.doi:
            bits.append(f"doi:{self.doi}")
        return " ".join(bits)


# Declared types accepted in ``inputs[*].type`` / ``outputs[*].type``.
_SCALAR_TYPES: dict[str, type] = {
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
}
_KNOWN_TYPES = set(_SCALAR_TYPES) | {
    "list[float]",
    "list[int]",
    "list[str]",
    "array",
    "dict",
    "path",
}


class IOParam(_Strict):
    """A single named input parameter with a declared type and default."""

    name: str
    type: str
    default: Any | None = None
    description: str | None = None

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in _KNOWN_TYPES:
            raise ValueError(
                f"unsupported input type {v!r}; expected one of {sorted(_KNOWN_TYPES)}"
            )
        return v


class OutputSpec(_Strict):
    """A single named output with a declared type."""

    name: str
    type: str
    description: str | None = None

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in _KNOWN_TYPES:
            raise ValueError(
                f"unsupported output type {v!r}; expected one of {sorted(_KNOWN_TYPES)}"
            )
        return v


class Validation(_Strict):
    """The validation contract: golden file, metric, tolerance."""

    golden: str = Field(description="Path to the golden file, relative to the lab dir.")
    metric: Metric
    tolerance: float = Field(gt=0.0)
    notes: str | None = None


class Environment(_Strict):
    """Pinned, reproducible environment descriptors (paths relative to lab dir)."""

    conda_lock: str | None = None
    dockerfile: str | None = None


class Manifest(_Strict):
    """The full, validated description of one lab."""

    id: str
    title: str
    description: str
    model_class: ModelClass
    source: Source
    provenance: str
    inputs: list[IOParam] = Field(default_factory=list)
    outputs: list[OutputSpec] = Field(default_factory=list)
    validation: Validation
    environment: Environment
    entrypoint: str = Field(description="``module:Callable`` pointing at the adapter class.")

    @field_validator("id")
    @classmethod
    def _id_is_slug(cls, v: str) -> str:
        if not v or not all(c.isalnum() or c in "-_" for c in v):
            raise ValueError("id must be a non-empty slug of [a-zA-Z0-9_-]")
        return v

    @field_validator("entrypoint")
    @classmethod
    def _entrypoint_shape(cls, v: str) -> str:
        if v.count(":") != 1 or not all(v.split(":")):
            raise ValueError("entrypoint must look like 'module:CallableName'")
        return v

    # ------------------------------------------------------------------ helpers

    def default_inputs(self) -> dict[str, Any]:
        """Return the declared default for every input (``None`` if unset)."""
        return {p.name: p.default for p in self.inputs}

    def input_types(self) -> dict[str, str]:
        """Map input name -> declared type string."""
        return {p.name: p.type for p in self.inputs}

    def coerce_inputs(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Merge overrides onto defaults, coercing string overrides to their type.

        ``overrides`` typically comes from the CLI as ``{name: "raw string"}``.
        Values already of a non-string type pass through untouched.
        """
        merged = self.default_inputs()
        types = self.input_types()
        for key, raw in (overrides or {}).items():
            if key not in types:
                raise KeyError(f"unknown input {key!r}; declared inputs: {sorted(types)}")
            merged[key] = coerce_value(types[key], raw)
        return merged


def coerce_value(type_str: str, raw: Any) -> Any:
    """Coerce a raw (often string) value to the manifest-declared type."""
    if not isinstance(raw, str):
        return raw
    raw = raw.strip()
    if type_str in _SCALAR_TYPES:
        if type_str == "bool":
            return raw.lower() in {"1", "true", "yes", "on"}
        return _SCALAR_TYPES[type_str](raw)
    if type_str.startswith("list["):
        inner = type_str[5:-1]
        if not raw:
            return []
        # Accept JSON lists or comma-separated values.
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [coerce_value(inner, str(x)) for x in parsed]
        return [coerce_value(inner, part) for part in raw.split(",")]
    if type_str in {"array", "dict"}:
        return json.loads(raw)
    # "path" or anything else -> passthrough string.
    return raw


def load_manifest(path: str | Path) -> Manifest:
    """Load and validate a ``manifest.yaml`` from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"manifest {path} did not parse to a mapping")
    return Manifest.model_validate(data)

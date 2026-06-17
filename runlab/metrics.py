# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Validation metrics.

Every metric compares a freshly computed quantity against the committed golden
reference and returns a :class:`MetricResult` ``(passed, value, detail)``:

* ``rmse`` -- root-mean-square error between two arrays.
* ``relative_l2`` -- ``||a - b|| / ||b||`` (relative L2 / Frobenius norm).
* ``feature_match`` -- per-feature relative error between two dicts of named
  scalar features (e.g. oscillation period, amplitude); passes only if *every*
  feature is within tolerance.
* ``prediction_parity`` -- maximum absolute difference between two prediction
  vectors (used to prove two implementations agree, e.g. ONNX vs the trainer).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class MetricResult(NamedTuple):
    """Outcome of a metric: ``(passed, value, detail)``.

    Tuple-unpackable as ``passed, value, detail = result`` exactly as specified,
    while also exposing named attributes for readability.
    """

    passed: bool
    value: float
    detail: str


def _as_array(x: object) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def rmse(a: object, b: object, tolerance: float) -> MetricResult:
    """Root-mean-square error; passes when ``rmse <= tolerance``."""
    av, bv = _as_array(a), _as_array(b)
    if av.shape != bv.shape:
        return MetricResult(False, float("inf"), f"shape mismatch {av.shape} vs {bv.shape}")
    value = float(np.sqrt(np.mean((av - bv) ** 2)))
    passed = value <= tolerance
    return MetricResult(passed, value, f"rmse={value:.6g} (tol={tolerance:g})")


def relative_l2(a: object, b: object, tolerance: float) -> MetricResult:
    """Relative L2 error ``||a - b|| / ||b||``; passes when ``<= tolerance``."""
    av, bv = _as_array(a), _as_array(b)
    if av.shape != bv.shape:
        return MetricResult(False, float("inf"), f"shape mismatch {av.shape} vs {bv.shape}")
    denom = float(np.linalg.norm(bv))
    if denom == 0.0:
        denom = 1.0
    value = float(np.linalg.norm(av - bv) / denom)
    passed = value <= tolerance
    return MetricResult(passed, value, f"relative_l2={value:.6g} (tol={tolerance:g})")


def prediction_parity(a: object, b: object, tolerance: float) -> MetricResult:
    """Max absolute difference between two prediction vectors."""
    av, bv = _as_array(a), _as_array(b)
    if av.shape != bv.shape:
        return MetricResult(False, float("inf"), f"shape mismatch {av.shape} vs {bv.shape}")
    value = float(np.max(np.abs(av - bv))) if av.size else 0.0
    passed = value <= tolerance
    return MetricResult(passed, value, f"max|a-b|={value:.6g} (tol={tolerance:g})")


def feature_match(a: dict[str, float], b: dict[str, float], tolerance: float) -> MetricResult:
    """Per-feature *relative* error between two dicts of named scalar features.

    Relative error for feature ``k`` is ``|a[k] - b[k]| / max(|b[k]|, eps)``.
    Passes only if every shared feature is within ``tolerance``. The reported
    ``value`` is the worst (largest) relative error across features.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return MetricResult(False, float("inf"), "feature_match requires dict inputs")
    keys = sorted(set(a) & set(b))
    if not keys:
        return MetricResult(False, float("inf"), "no shared feature keys to compare")
    missing = sorted(set(b) - set(a))
    eps = 1e-12
    worst = 0.0
    parts: list[str] = []
    for k in keys:
        rel = abs(float(a[k]) - float(b[k])) / max(abs(float(b[k])), eps)
        worst = max(worst, rel)
        flag = "ok" if rel <= tolerance else "FAIL"
        parts.append(f"{k}: got={float(a[k]):.6g} ref={float(b[k]):.6g} rel={rel:.4f} [{flag}]")
    passed = worst <= tolerance
    if missing:
        passed = False
        parts.append(f"missing features in result: {missing}")
    detail = f"max_rel={worst:.4f} (tol={tolerance:g}); " + "; ".join(parts)
    return MetricResult(passed, worst, detail)


# Registry so the orchestrator can dispatch by the manifest's metric name.
ARRAY_METRICS = {
    "rmse": rmse,
    "relative_l2": relative_l2,
    "prediction_parity": prediction_parity,
}
FEATURE_METRICS = {
    "feature_match": feature_match,
}
ALL_METRICS = {**ARRAY_METRICS, **FEATURE_METRICS}

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Integration tests: every discovered lab loads, runs, and validates.

These exercise the real models and so require the lab dependencies (see the
per-lab extras in pyproject.toml). If a lab's dependencies are not installed,
that lab's run/validate tests are skipped rather than failed.
"""

from __future__ import annotations

import numpy as np
import pytest

from runlab.core import discover_labs, load_lab, validate_lab

LABS = discover_labs()
LAB_IDS = sorted(LABS)


def _load_or_skip(lab_id: str):
    try:
        return load_lab(lab_id)
    except (ImportError, ModuleNotFoundError) as exc:  # missing optional lab deps
        pytest.skip(f"dependencies missing for {lab_id}: {exc}")
    except RuntimeError as exc:
        if "install" in str(exc).lower() or "not found" in str(exc).lower():
            pytest.skip(f"environment not ready for {lab_id}: {exc}")
        raise


def test_at_least_four_labs_discovered():
    assert len(LAB_IDS) >= 4, f"expected >=4 labs, found {LAB_IDS}"


@pytest.mark.parametrize("lab_id", LAB_IDS)
def test_lab_manifest_and_golden_present(lab_id):
    info = LABS[lab_id]
    assert info.ok, info.error
    golden = info.dir / info.manifest.validation.golden
    assert golden.exists(), f"missing golden file {golden}"


@pytest.mark.parametrize("lab_id", LAB_IDS)
def test_lab_loads_and_describes(lab_id):
    lab = _load_or_skip(lab_id)
    text = lab.describe()
    assert lab_id in text
    assert lab.manifest.id == lab_id


@pytest.mark.parametrize("lab_id", LAB_IDS)
def test_lab_validates_against_golden(lab_id):
    lab = _load_or_skip(lab_id)
    report = validate_lab(lab)
    if report.error and ("No module named" in report.error or "install" in report.error.lower()):
        pytest.skip(f"dependencies missing for {lab_id}: {report.error}")
    assert report.passed, f"{lab_id} failed validation: {report.detail or report.error}"
    assert np.isfinite(report.value)

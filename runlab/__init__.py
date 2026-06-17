# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab.
#
# RunLab is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
"""RunLab: package published biology models into standardized, runnable labs.

RunLab turns a published computational-biology model into a *lab*: a
self-contained folder with a validated manifest, a uniform adapter, committed
golden outputs, and a pinned environment. The framework discovers labs, runs
them through one interface, and validates their output against the golden
reference using the metric and tolerance declared in the manifest.
"""

from __future__ import annotations

__version__ = "0.1.0"

from runlab.core import (
    Lab,
    LabInfo,
    ValidationReport,
    discover_labs,
    load_lab,
    run_lab,
    validate_lab,
)
from runlab.manifest import (
    Manifest,
    Metric,
    ModelClass,
    load_manifest,
)

__all__ = [
    "__version__",
    "Lab",
    "LabInfo",
    "ValidationReport",
    "discover_labs",
    "load_lab",
    "run_lab",
    "validate_lab",
    "Manifest",
    "Metric",
    "ModelClass",
    "load_manifest",
]

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""(Re)generate a lab's golden file from a canonical adapter run.

For labs whose golden is a *recomputed canonical run* (ode, stochastic,
mechanistic), this runs the adapter with the manifest's default inputs, takes
``validation_payload``, and writes ``golden/golden.json`` in the shape the
validator expects (``features`` for feature_match, ``array`` otherwise).

NOTE: solubility-onnx is special -- its golden holds the *original framework*
(scikit-learn) predictions and is written by that lab's build_model.py, so do
NOT regenerate it here.

Usage:  python scripts/make_golden.py <lab-id> [<lab-id> ...]
"""

from __future__ import annotations

import json
import sys

import numpy as np

from runlab import metrics
from runlab.core import discover_labs, load_lab, run_lab


def make_golden(lab_id: str) -> None:
    labs = discover_labs()
    if lab_id not in labs:
        raise SystemExit(f"lab {lab_id!r} not found")
    lab = load_lab(lab_id)
    metric = lab.manifest.validation.metric.value
    outputs = run_lab(lab, {})  # manifest defaults == canonical validation inputs
    payload = lab.validation_payload(outputs)

    golden_path = lab.lab_dir / lab.manifest.validation.golden
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if golden_path.exists():
        existing = json.loads(golden_path.read_text(encoding="utf-8"))

    if metric in metrics.FEATURE_METRICS:
        golden = {"metric": metric, "features": {k: float(v) for k, v in payload.items()}}
    else:
        arr = np.asarray(payload, dtype=float).ravel()
        golden = {"metric": metric, "array": [float(x) for x in arr]}
    if "note" in existing:
        golden["note"] = existing["note"]

    golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[golden] {lab_id} ({metric}) -> {golden_path}")
    print(f"         {json.dumps(golden.get('features', {'len': len(golden.get('array', []))}))}")


if __name__ == "__main__":
    ids = sys.argv[1:]
    if not ids:
        raise SystemExit("usage: python scripts/make_golden.py <lab-id> [<lab-id> ...]")
    for lid in ids:
        make_golden(lid)

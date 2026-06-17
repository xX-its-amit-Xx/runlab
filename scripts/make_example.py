# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Generate a lab's committed ``examples/`` outputs by running its adapter.

Reads ``labs/<id>/examples/input.json`` (a dict of input overrides), runs the
lab, and writes the expected outputs + a figure into ``labs/<id>/examples/``
using the same serializer as ``runlab run``. Re-run after changing a model.

Usage:  python scripts/make_example.py <lab-id> [<lab-id> ...]
"""

from __future__ import annotations

import json
import sys

from runlab.core import default_labs_dir, discover_labs, load_lab, run_lab, write_outputs


def make_example(lab_id: str) -> None:
    labs = discover_labs()
    if lab_id not in labs:
        raise SystemExit(f"lab {lab_id!r} not found in {default_labs_dir()}")
    lab_dir = labs[lab_id].dir
    ex_dir = lab_dir / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    input_path = ex_dir / "input.json"
    overrides = json.loads(input_path.read_text(encoding="utf-8")) if input_path.exists() else {}

    lab = load_lab(lab_id)
    outputs = run_lab(lab, overrides)
    merged = lab.manifest.coerce_inputs(overrides)
    written = write_outputs(ex_dir, lab, merged, outputs)
    # Name the JSON view explicitly as the committed expected output.
    if "outputs.json" in written:
        (ex_dir / "outputs.json").replace(ex_dir / "expected_output.json")
    print(f"[example] {lab_id}: wrote {sorted(p.name for p in ex_dir.iterdir())}")


if __name__ == "__main__":
    ids = sys.argv[1:]
    if not ids:
        raise SystemExit("usage: python scripts/make_example.py <lab-id> [<lab-id> ...]")
    for lid in ids:
        make_example(lid)

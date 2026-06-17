# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Assemble the INDRA -> PySB model and write committed provenance artifacts.

Writes:
  * model/assembled_model.sbml   -- the exported SBML model
  * model/statements.txt         -- the INDRA statements in English
  * model/model_summary.json     -- monomers, species, reactions, parameters

Run:  python labs/indra-pysb-mechanism/build_model.py
Requires a 'perl' interpreter on PATH (for the bundled BioNetGen).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapter import assemble_model, build_statements, configure_bng  # noqa: E402


def main() -> int:
    model_dir = HERE / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    bng = configure_bng()
    print(f"[bng] BNGPATH = {bng}")

    statements = build_statements()
    model = assemble_model(statements)

    from pysb.bng import generate_equations
    from pysb.export import export

    generate_equations(model, verbose=False)
    print(f"[model] {len(model.species)} species, {len(model.reactions)} reactions")

    sbml = export(model, "sbml")
    (model_dir / "assembled_model.sbml").write_text(sbml, encoding="utf-8")
    print(f"[sbml] wrote model/assembled_model.sbml ({len(sbml)} chars)")

    (model_dir / "statements.txt").write_text(
        "\n".join(f"{i + 1}. {st}" for i, st in enumerate(statements)) + "\n",
        encoding="utf-8",
    )

    summary = {
        "statements": [str(st) for st in statements],
        "monomers": {
            m.name: {"sites": list(m.sites), "states": dict(m.site_states)} for m in model.monomers
        },
        "parameters": {p.name: p.value for p in model.parameters},
        "species": [str(s) for s in model.species],
        "rules": [r.name for r in model.rules],
        "n_species": len(model.species),
        "n_reactions": len(model.reactions),
    }
    (model_dir / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[summary] wrote model/model_summary.json")
    for st in statements:
        print(f"   - {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

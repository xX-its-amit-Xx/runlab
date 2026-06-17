# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Build and EXECUTE the cookbook notebooks, committing real outputs.

Each notebook runs one lab end-to-end on real data/models, renders its figure,
validates against the golden reference, and saves artifacts (figure PNG, CSVs,
outputs.json, validation JSON) under cookbook/outputs/<lab-id>/.

Run:  python scripts/build_cookbook.py
Requires the dev extra (nbformat/nbconvert/ipykernel) + all lab deps + perl.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parent.parent
COOKBOOK = REPO / "cookbook"


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


SETUP = """
import json, pathlib
import matplotlib
import matplotlib.pyplot as plt
from runlab.core import load_lab, run_lab, validate_lab, write_outputs

LAB_ID = "{lab_id}"
OUT = pathlib.Path("outputs") / LAB_ID
OUT.mkdir(parents=True, exist_ok=True)
print("RunLab cookbook — lab:", LAB_ID)
"""

DESCRIBE = """
lab = load_lab(LAB_ID)
print(lab.describe())
"""

VALIDATE = """
report = validate_lab(load_lab(LAB_ID))
print(f"{report.status()}  metric={report.metric}  value={report.value:.6g}  tol={report.tolerance:g}")
print(report.detail or report.error)
(OUT / "validation.json").write_text(json.dumps({
    "lab_id": report.lab_id, "status": report.status(), "passed": report.passed,
    "metric": report.metric, "value": report.value, "tolerance": report.tolerance,
    "detail": report.detail,
}, indent=2))
assert report.passed, report.detail or report.error
"""


def lab_cells(lab_id, intro_md, run_code, fig_caption):
    return [
        md(intro_md),
        code(SETUP.format(lab_id=lab_id)),
        md(
            "### Inspect the lab\nThe manifest is the contract: provenance, typed I/O, and the validation metric."
        ),
        code(DESCRIBE),
        md("### Run the model on real inputs"),
        code(run_code),
        md(f"### Figure\n{fig_caption}"),
        code(
            "fig = lab.figure(inputs, out)\n"
            "fig.savefig(OUT / 'figure.png', dpi=130, bbox_inches='tight')\n"
            "written = write_outputs(OUT, lab, inputs, out)\n"
            "print('wrote:', sorted(p.name for p in OUT.iterdir()))\n"
            "fig"
        ),
        md("### Validate against the committed golden reference"),
        code(VALIDATE),
    ]


NOTEBOOKS = {
    "01_repressilator_ode": dict(
        lab_id="repressilator-ode",
        intro_md=(
            "# Repressilator (deterministic ODE)\n\n"
            "The repressilator (Elowitz & Leibler, *Nature* 2000, "
            "[doi:10.1038/35002125](https://doi.org/10.1038/35002125)) is a synthetic "
            "three-gene oscillator. We fetch the published model from EBI BioModels "
            "(BIOMD0000000012) and simulate it deterministically with libRoadRunner.\n\n"
            "**License:** model CC0 (BioModels); code GPL-3.0-or-later."
        ),
        run_code=(
            "inputs = {'t_end': 1000.0, 'n_points': 2000}\n"
            "out = run_lab(lab, inputs)\n"
            "print('backend:', out['backend'])\n"
            "print('period (min):', round(out['features']['period'], 2))\n"
            "print('amplitude (copies):', round(out['features']['amplitude'], 1))"
        ),
        fig_caption="Sustained oscillations of the three repressor proteins (PX/PY/PZ).",
    ),
    "02_repressilator_stochastic": dict(
        lab_id="repressilator-stochastic",
        intro_md=(
            "# Repressilator (stochastic, Gillespie SSA)\n\n"
            "The **same** three-gene network as notebook 01, re-implemented in GillesPy2 "
            "and simulated with the exact stochastic simulation algorithm over an ensemble "
            "with a fixed seed. Where the ODE gives one smooth curve, here we get a "
            "*distribution* of noisy trajectories.\n\n"
            "**License:** topology from BIOMD0000000012 (CC0); code GPL-3.0-or-later."
        ),
        run_code=(
            "inputs = {'n_trajectories': 30, 't_end': 1000.0}\n"
            "out = run_lab(lab, inputs)\n"
            "print('mean period (min):', round(out['features']['mean_period'], 2))\n"
            "print('CV of period:', round(out['features']['cv_period'], 3))\n"
            "print('trajectories that oscillated:', out['features']['n_oscillating'], '/', inputs['n_trajectories'])"
        ),
        fig_caption=(
            "Ensemble of stochastic PX trajectories (thin) with the ensemble mean (bold). "
            "Intrinsic noise broadens the period vs the deterministic model."
        ),
    ),
    "03_solubility_onnx": dict(
        lab_id="solubility-onnx",
        intro_md=(
            "# Aqueous solubility (ESOL) via ONNX\n\n"
            "A scikit-learn RandomForest trained on the ESOL/Delaney dataset (Delaney 2004, "
            "[doi:10.1021/ci034243x](https://doi.org/10.1021/ci034243x)) with RDKit Morgan "
            "fingerprints, exported to **ONNX**. The adapter runs inference with onnxruntime "
            "only — no scikit-learn/torch at run time.\n\n"
            "**License:** dataset MIT (MoleculeNet); code GPL-3.0-or-later."
        ),
        run_code=(
            "import json, pathlib\n"
            "meta = json.loads((lab.lab_dir / 'model' / 'model_meta.json').read_text())\n"
            "print('held-out RMSE:', round(meta['test_rmse'], 3), ' R2:', round(meta['test_r2'], 3))\n"
            "inputs = {}  # default = committed held-out set\n"
            "out = run_lab(lab, inputs)\n"
            "print('scored molecules:', len(out['logS']))"
        ),
        fig_caption="Predicted vs measured logS on the held-out set (ONNX Runtime inference).",
    ),
    "04_indra_pysb_mechanism": dict(
        lab_id="indra-pysb-mechanism",
        intro_md=(
            "# MAPK cascade: INDRA → PySB → ODE\n\n"
            "A canonical RAF→MEK→ERK→RSK phosphorylation cascade encoded as hard-coded "
            "INDRA Statements, assembled into an executable PySB model, expanded to a "
            "reaction network by BioNetGen, simulated as ODEs, and exported to SBML — "
            "*literature-style mechanism → runnable model*.\n\n"
            "**License:** INDRA/PySB BSD-2; code GPL-3.0-or-later."
        ),
        run_code=(
            "for st in lab.statements:\n"
            "    print(' -', st)\n"
            "inputs = {'t_end': 2000.0, 'n_points': 400}\n"
            "out = run_lab(lab, inputs)\n"
            "print('network:', out['n_species'], 'species,', out['n_reactions'], 'reactions')\n"
            "print('exported SBML:', out['sbml_file'])"
        ),
        fig_caption="Staggered activation down the cascade: MEK-p, then ERK-p, then RSK-p.",
    ),
}


def main() -> int:
    COOKBOOK.mkdir(exist_ok=True)
    (COOKBOOK / "outputs").mkdir(exist_ok=True)
    for name, spec in NOTEBOOKS.items():
        nb = new_notebook()
        nb.cells = lab_cells(
            spec["lab_id"], spec["intro_md"], spec["run_code"], spec["fig_caption"]
        )
        nb.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
        path = COOKBOOK / f"{name}.ipynb"
        print(f"[exec] {name} ...")
        client = NotebookClient(
            nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(COOKBOOK)}}
        )
        client.execute()
        nbformat.write(nb, path)
        print(f"[done] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

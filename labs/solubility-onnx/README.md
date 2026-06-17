<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# solubility-onnx

Predict **aqueous solubility (logS)** of small molecules from SMILES, with a model
trained in scikit-learn and served through **ONNX Runtime** — portable, framework-
independent inference.

- **Dataset:** ESOL / Delaney aqueous solubility (1128 compounds), MoleculeNet.
- **Paper:** Delaney, J. S. (2004). *ESOL: Estimating Aqueous Solubility Directly from
  Molecular Structure.* J. Chem. Inf. Comput. Sci. 44(3), 1000–1005. DOI:
  [10.1021/ci034243x](https://doi.org/10.1021/ci034243x).
- **License:** dataset MIT (MoleculeNet/DeepChem); model & code GPL-3.0-or-later.
- **Model class:** `ml`

## What it does

`build_model.py` fetches the dataset (committed under `data/` for offline reproducibility),
computes **RDKit Morgan fingerprints** (radius 2, 2048 bits), trains a
**RandomForestRegressor** (`n_estimators=300`, `max_depth=18`, `seed=42`) on a fixed
90/10 split, and exports the model to **ONNX** (skl2onnx, opset 17). The runtime
`adapter.py` depends only on **onnxruntime + rdkit + numpy** — no scikit-learn or torch.

Held-out performance (committed in `model/model_meta.json`):

| metric | value |
|--------|-------|
| test RMSE | **1.146** |
| test R²   | **0.749** |

## Run it

```bash
pip install -e ".[solubility-onnx]"           # adapter runtime: onnxruntime + rdkit
runlab run solubility-onnx -p smiles='["CCO","c1ccccc1","CC(=O)Oc1ccccc1C(=O)O"]'
runlab validate solubility-onnx               # prediction_parity vs the sklearn model

# To retrain/re-export (heavier toolchain):
pip install -e ".[solubility-train]" && python labs/solubility-onnx/build_model.py
```

## Expected output

Predicted logS per molecule. Validation uses **`prediction_parity`** (tolerance `1e-4`):
the golden file holds the *original scikit-learn* predictions on the 113-molecule
held-out set, and the ONNX adapter must reproduce them. Observed max |ONNX − sklearn| =
**1.6 × 10⁻⁶** → **PASS**.

The figure shows predicted vs measured logS on the held-out set (ONNX inference):

![ESOL predicted vs measured](examples/figure.png)

See also [`cookbook/03_solubility_onnx.ipynb`](../../cookbook/03_solubility_onnx.ipynb).

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Build/retrain the ESOL solubility model and (re)generate committed artifacts.

This is the BUILD-TIME toolchain (scikit-learn + skl2onnx). It:

  1. Fetches the ESOL/Delaney aqueous-solubility dataset (MoleculeNet).
  2. Featurizes SMILES with RDKit Morgan/ECFP fingerprints.
  3. Trains a RandomForestRegressor on a fixed 90/10 split.
  4. Exports the model to ONNX (skl2onnx) and sanity-checks ONNX vs sklearn.
  5. Writes model/, golden/ and example artifacts that the (lean) adapter uses.

Run:  python labs/solubility-onnx/build_model.py
The adapter itself depends only on onnxruntime + rdkit + numpy.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapter import morgan_fingerprints  # noqa: E402  (local import after sys.path)

SEED = 42
RADIUS = 2
N_BITS = 2048
N_ESTIMATORS = 300
MAX_DEPTH = 18
TEST_FRACTION = 0.10
TARGET_OPSET = 17

DATASET_URLS = [
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
    "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv",
    "https://raw.githubusercontent.com/openforcefield/openff-toolkit/main/examples/external/delaney-processed.csv",
]
SMILES_COL = "smiles"
TARGET_COL = "measured log solubility in mols per litre"


def fetch_dataset(cache: Path) -> pd.DataFrame:
    """Fetch delaney-processed.csv (cached + committed for offline reproducibility)."""
    if cache.exists():
        print(f"[data] using cached dataset {cache}")
        return pd.read_csv(cache)
    last_err: Exception | None = None
    for url in DATASET_URLS:
        try:
            print(f"[data] fetching {url}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if SMILES_COL in df.columns and TARGET_COL in df.columns:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(resp.text, encoding="utf-8")
                print(f"[data] cached -> {cache}  ({len(df)} rows)")
                return df
            print(f"[data] columns unexpected at {url}: {list(df.columns)[:3]}...")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[data] failed {url}: {exc}")
    raise RuntimeError(f"could not fetch ESOL dataset from any mirror: {last_err}")


def main() -> int:
    model_dir = HERE / "model"
    golden_dir = HERE / "golden"
    data_dir = HERE / "data"
    for d in (model_dir, golden_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    df = fetch_dataset(data_dir / "delaney-processed.csv")
    smiles_all = df[SMILES_COL].astype(str).tolist()
    y_all = df[TARGET_COL].astype(float).to_numpy()

    X, valid_smiles, dropped = morgan_fingerprints(smiles_all, RADIUS, N_BITS)
    # Align targets to the molecules that parsed, in valid_smiles order (dup-safe).
    smi_to_y: dict[str, float] = {}
    for s, y in zip(smiles_all, y_all, strict=True):
        smi_to_y.setdefault(s, float(y))
    y = np.array([smi_to_y[s] for s in valid_smiles], dtype=float)
    print(f"[feat] {X.shape[0]} molecules featurized ({len(dropped)} dropped), {N_BITS} bits")

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test, smi_train, smi_test = train_test_split(
        X, y, valid_smiles, test_size=TEST_FRACTION, random_state=SEED
    )
    rf = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    sk_test_pred = rf.predict(X_test).astype(float)
    rmse = float(np.sqrt(mean_squared_error(y_test, sk_test_pred)))
    r2 = float(r2_score(y_test, sk_test_pred))
    print(
        f"[train] test RMSE={rmse:.4f}  R2={r2:.4f}  (n_train={len(y_train)}, n_test={len(y_test)})"
    )

    # --- export to ONNX ---
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    onx = convert_sklearn(
        rf,
        initial_types=[("input", FloatTensorType([None, N_BITS]))],
        target_opset=TARGET_OPSET,
    )
    onnx_path = model_dir / "solubility_rf.onnx"
    onnx_path.write_bytes(onx.SerializeToString())
    print(f"[onnx] wrote {onnx_path}  ({onnx_path.stat().st_size/1e6:.2f} MB)")

    # --- ONNX vs sklearn parity on the held-out set ---
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    onnx_test_pred = np.asarray(
        sess.run([out_name], {in_name: X_test.astype(np.float32)})[0], dtype=float
    ).ravel()
    max_parity = float(np.max(np.abs(onnx_test_pred - sk_test_pred)))
    print(f"[parity] max|ONNX - sklearn| on held-out set = {max_parity:.3e}")

    # --- write artifacts ---
    meta = {
        "radius": RADIUS,
        "n_bits": N_BITS,
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_rmse": rmse,
        "test_r2": r2,
        "onnx_vs_sklearn_max_abs_diff": max_parity,
        "target_opset": TARGET_OPSET,
        "dataset": "ESOL / Delaney (MoleculeNet, delaney-processed.csv)",
    }
    (model_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    (model_dir / "holdout.json").write_text(
        json.dumps({"smiles": list(smi_test), "measured": [float(v) for v in y_test]}, indent=2),
        encoding="utf-8",
    )

    golden = {
        "metric": "prediction_parity",
        "array": [float(v) for v in sk_test_pred],
        "note": (
            "Original-framework (scikit-learn RandomForest) predictions on the held-out "
            "set. The ONNX adapter must reproduce these within tolerance. "
            f"Observed max|ONNX-sklearn|={max_parity:.3e} at build time."
        ),
    }
    (golden_dir / "golden.json").write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[golden] wrote {golden_dir / 'golden.json'}  (n={len(sk_test_pred)})")

    print("\nSUMMARY")
    print(f"  test RMSE = {rmse:.4f}")
    print(f"  test R2   = {r2:.4f}")
    print(f"  ONNX parity (max abs diff) = {max_parity:.3e}")
    print("  -> set manifest validation.tolerance comfortably above the parity value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Adapter for the ESOL aqueous-solubility lab.

Runtime dependencies are deliberately limited to **onnxruntime + rdkit + numpy**
(no scikit-learn, no torch). The model was trained and exported to ONNX by
``build_model.py``; this adapter only featurizes SMILES and runs inference.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from runlab.core import Lab


def morgan_fingerprints(
    smiles: list[str], radius: int, n_bits: int
) -> tuple[np.ndarray, list[str], list[str]]:
    """Compute Morgan/ECFP fingerprints for a list of SMILES.

    Returns ``(X, valid_smiles, dropped_smiles)`` where ``X`` is a
    ``float32`` array of shape ``(len(valid), n_bits)``. Unparsable SMILES are
    dropped and reported separately. Uses the modern RDKit fingerprint
    generator so behaviour is stable across RDKit versions.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    rows: list[np.ndarray] = []
    valid: list[str] = []
    dropped: list[str] = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            dropped.append(smi)
            continue
        rows.append(gen.GetFingerprintAsNumPy(mol).astype(np.float32))
        valid.append(smi)
    if rows:
        X = np.vstack(rows).astype(np.float32)
    else:
        X = np.zeros((0, n_bits), dtype=np.float32)
    return X, valid, dropped


class SolubilityONNXLab(Lab):
    """RandomForest ESOL solubility model served through ONNX Runtime."""

    def load(self) -> None:
        import onnxruntime as ort

        meta_path = self.lab_dir / "model" / "model_meta.json"
        holdout_path = self.lab_dir / "model" / "holdout.json"
        onnx_path = self.lab_dir / "model" / "solubility_rf.onnx"
        for p in (meta_path, holdout_path, onnx_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"missing model artifact {p}; (re)build with build_model.py"
                )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.holdout: dict[str, Any] = json.loads(holdout_path.read_text(encoding="utf-8"))
        self.radius = int(self.meta["radius"])
        self.n_bits = int(self.meta["n_bits"])
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input_name = self.session.get_inputs()[0].name
        self._output_name = self.session.get_outputs()[0].name

    def _predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=float)
        out = self.session.run([self._output_name], {self._input_name: X})[0]
        return np.asarray(out, dtype=float).ravel()

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        smiles = inputs.get("smiles")
        if not smiles:
            smiles = list(self.holdout["smiles"])
            measured = self.holdout.get("measured")
        else:
            measured = None
        X, valid, dropped = morgan_fingerprints(smiles, self.radius, self.n_bits)
        preds = self._predict(X)
        outputs: dict[str, Any] = {
            "smiles": valid,
            "logS": preds,
            "n_dropped": len(dropped),
        }
        if dropped:
            outputs["dropped"] = dropped
        if measured is not None and len(measured) == len(valid):
            outputs["measured"] = np.asarray(measured, dtype=float)
        # validation_payload uses outputs["logS"] (ONNX preds on the held-out set).
        return outputs

    def validation_payload(self, outputs: dict[str, Any]) -> Any:
        return outputs["logS"]

    def figure(self, inputs: dict[str, Any], outputs: dict[str, Any]):
        import matplotlib.pyplot as plt

        preds = np.asarray(outputs["logS"], dtype=float)
        if "measured" in outputs:
            measured = np.asarray(outputs["measured"], dtype=float)
            rmse = float(np.sqrt(np.mean((preds - measured) ** 2)))
            ss_res = float(np.sum((measured - preds) ** 2))
            ss_tot = float(np.sum((measured - measured.mean()) ** 2)) or 1.0
            r2 = 1.0 - ss_res / ss_tot
            fig, ax = plt.subplots(figsize=(5.5, 5.5))
            ax.scatter(measured, preds, s=18, alpha=0.6, edgecolor="none")
            lo = float(min(measured.min(), preds.min())) - 0.5
            hi = float(max(measured.max(), preds.max())) + 0.5
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel("measured logS (mol/L)")
            ax.set_ylabel("predicted logS (ONNX)")
            ax.set_title(f"ESOL held-out set\nRMSE={rmse:.3f}, $R^2$={r2:.3f}, n={len(preds)}")
            ax.legend(loc="upper left")
        else:
            fig, ax = plt.subplots(figsize=(max(5.0, 0.5 * len(preds)), 4.5))
            labels = [s if len(s) <= 16 else s[:13] + "..." for s in outputs["smiles"]]
            ax.bar(range(len(preds)), preds, color="#3a7ca5")
            ax.set_xticks(range(len(preds)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("predicted logS (mol/L)")
            ax.set_title("Predicted aqueous solubility")
        fig.tight_layout()
        return fig

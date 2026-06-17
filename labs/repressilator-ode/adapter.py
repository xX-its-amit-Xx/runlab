# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Adapter for the Elowitz & Leibler (2000) repressilator (deterministic ODE).

Primary backend: libRoadRunner simulates the committed SBML directly (the
authoritative path). Fallback: if roadrunner is unavailable, SciPy ``solve_ivp``
integrates the standard repressilator ODE system, with the base parameters read
from the same SBML (so the fallback stays faithful to the published model).

Validation metric is ``feature_match`` on the oscillation *period* and
*amplitude* of protein PX.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from runlab.core import Lab

PROTEINS = ["PX", "PY", "PZ"]
MRNAS = ["X", "Y", "Z"]
ALL_SPECIES = PROTEINS + MRNAS


def oscillation_features(
    t: np.ndarray, y: np.ndarray, transient_frac: float = 0.3
) -> dict[str, float]:
    """Estimate oscillation period and peak-to-peak amplitude of ``y(t)``.

    The transient is discarded, peaks/troughs are detected on the steady portion,
    and the period is the mean peak-to-peak time spacing (FFT fallback if too few
    peaks). Amplitude is the steady-state max minus min.
    """
    from scipy.signal import find_peaks

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    start = int(transient_frac * n)
    tt, yy = t[start:], y[start:]
    rng = float(yy.max() - yy.min())
    amplitude = rng
    if rng <= 0:
        return {"period": float("nan"), "amplitude": 0.0}

    peaks, _ = find_peaks(yy, prominence=0.25 * rng)
    if len(peaks) >= 2:
        period = float(np.mean(np.diff(tt[peaks])))
    else:
        # FFT fallback: dominant non-zero frequency.
        yd = yy - yy.mean()
        dt = float(np.mean(np.diff(tt)))
        freqs = np.fft.rfftfreq(len(yd), d=dt)
        power = np.abs(np.fft.rfft(yd))
        power[0] = 0.0
        k = int(np.argmax(power))
        period = float(1.0 / freqs[k]) if freqs[k] > 0 else float("nan")
    return {"period": period, "amplitude": amplitude}


class RepressilatorODELab(Lab):
    """Deterministic ODE simulation of the repressilator from BioModels SBML."""

    def load(self) -> None:
        source_path = self.lab_dir / "model" / "source.json"
        if not source_path.exists():
            raise FileNotFoundError(
                f"missing {source_path}; run build_model.py to fetch the SBML from BioModels"
            )
        self.source = json.loads(source_path.read_text(encoding="utf-8"))
        self.sbml_path = self.lab_dir / "model" / self.source["sbml_file"]
        if not self.sbml_path.exists():
            raise FileNotFoundError(f"missing SBML {self.sbml_path}; run build_model.py")

        self.backend = "scipy"
        self._rr = None
        try:
            import roadrunner

            self._rr = roadrunner.RoadRunner(str(self.sbml_path))
            self.backend = "roadrunner"
        except Exception:  # noqa: BLE001 - fall back to SciPy
            self._params = self._read_base_params()

    # -- SciPy fallback support ------------------------------------------- #
    def _read_base_params(self) -> dict[str, float]:
        import libsbml

        model = libsbml.readSBMLFromFile(str(self.sbml_path)).getModel()
        raw = {
            model.getParameter(i).getId(): model.getParameter(i).getValue()
            for i in range(model.getNumParameters())
        }
        ln2 = math.log(2.0)
        tau_mRNA = raw["tau_mRNA"]
        tau_prot = raw["tau_prot"]
        eff = raw["eff"]
        ps_a = raw["ps_a"]
        ps_0 = raw["ps_0"]
        t_ave = tau_mRNA / ln2
        return {
            "n": raw["n"],
            "KM": raw["KM"],
            "kd_mRNA": ln2 / tau_mRNA,
            "kd_prot": ln2 / tau_prot,
            "k_tl": eff / t_ave,
            "a_tr": (ps_a - ps_0) * 60.0,
            "a0_tr": ps_0 * 60.0,
        }

    def _scipy_simulate(
        self, t_end: float, n_points: int
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        from scipy.integrate import solve_ivp

        p = self._params
        n, KM = p["n"], p["KM"]
        kd_m, kd_p, k_tl, a_tr, a0_tr = (
            p["kd_mRNA"],
            p["kd_prot"],
            p["k_tl"],
            p["a_tr"],
            p["a0_tr"],
        )

        def hill(rep: float) -> float:
            return a0_tr + a_tr * KM**n / (KM**n + rep**n)

        def rhs(_t: float, s: np.ndarray) -> list[float]:
            PX, PY, PZ, X, Y, Z = s
            return [
                k_tl * X - kd_p * PX,  # dPX
                k_tl * Y - kd_p * PY,  # dPY
                k_tl * Z - kd_p * PZ,  # dPZ
                hill(PZ) - kd_m * X,  # dX  (X repressed by PZ)
                hill(PX) - kd_m * Y,  # dY  (Y repressed by PX)
                hill(PY) - kd_m * Z,  # dZ  (Z repressed by PY)
            ]

        # Initial conditions from the SBML (Y starts at 20, others 0).
        y0 = [0.0, 0.0, 0.0, 0.0, 20.0, 0.0]
        t_eval = np.linspace(0.0, t_end, n_points)
        sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_eval, method="LSODA", rtol=1e-8, atol=1e-8)
        arrays = {sp: sol.y[i] for i, sp in enumerate(ALL_SPECIES)}
        return sol.t, arrays

    # -- run -------------------------------------------------------------- #
    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        t_end = float(inputs.get("t_end", 1000.0))
        n_points = int(inputs.get("n_points", 2000))
        transient_frac = float(inputs.get("transient_frac", 0.3))

        if self._rr is not None:
            self._rr.reset()
            self._rr.timeCourseSelections = ["time"] + ALL_SPECIES
            res = np.asarray(self._rr.simulate(0.0, t_end, n_points), dtype=float)
            t = res[:, 0]
            arrays = {sp: res[:, i + 1] for i, sp in enumerate(ALL_SPECIES)}
        else:
            t, arrays = self._scipy_simulate(t_end, n_points)

        feats = oscillation_features(t, arrays["PX"], transient_frac)
        outputs: dict[str, Any] = {"t": t}
        outputs.update(arrays)
        outputs["features"] = feats
        outputs["backend"] = self.backend
        return outputs

    def validation_payload(self, outputs: dict[str, Any]) -> Any:
        return outputs["features"]

    def figure(self, inputs: dict[str, Any], outputs: dict[str, Any]):
        import matplotlib.pyplot as plt

        t = np.asarray(outputs["t"], dtype=float)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = {"PX": "#d62728", "PY": "#2ca02c", "PZ": "#1f77b4"}
        for sp in PROTEINS:
            ax.plot(t, np.asarray(outputs[sp], dtype=float), label=sp, color=colors[sp], lw=1.6)
        feats = outputs.get("features", {})
        ax.set_xlabel("time (min)")
        ax.set_ylabel("protein copies")
        title = f"Repressilator ({self.source.get('accession', '?')}, {outputs.get('backend')})"
        if feats.get("period") == feats.get("period"):  # not NaN
            title += f"\nperiod={feats['period']:.1f} min, amplitude={feats['amplitude']:.0f}"
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=3)
        fig.tight_layout()
        return fig

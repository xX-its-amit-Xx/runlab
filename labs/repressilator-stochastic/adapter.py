# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Adapter for the repressilator simulated stochastically (Gillespie SSA).

This is the *same* three-gene network as ``repressilator-ode``, re-implemented
as a GillesPy2 model and simulated with the exact stochastic simulation
algorithm (SSA) over an ensemble of trajectories with a fixed seed. To keep the
SSA tractable in pure Python (no C compiler required) the copy numbers are
reduced by a system-size factor ``scale`` (Omega): production rates and the
repression threshold KM are divided by ``scale``, which leaves the deterministic
dynamics (period, relative shape) invariant while lowering molecule counts -- so
intrinsic noise is also more visible, which is the whole point of the lab.

Validation metric is ``feature_match`` on the ensemble mean oscillation period
and the coefficient of variation (CV) of the period across trajectories.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from runlab.core import Lab

PROTEINS = ["PX", "PY", "PZ"]
MRNAS = ["X", "Y", "Z"]

# Base (unscaled) parameters, identical to the deterministic BIOMD0000000012 model.
LN2 = math.log(2.0)
TAU_MRNA = 2.0
TAU_PROT = 10.0
EFF = 20.0
PS_A = 0.5
PS_0 = 0.0005
N_HILL = 2.0
KM_BASE = 40.0


def _period_of(t: np.ndarray, y: np.ndarray, transient_frac: float) -> float:
    """Mean peak-to-peak period of one trajectory (NaN if it does not oscillate)."""
    from scipy.signal import find_peaks

    n = len(t)
    start = int(transient_frac * n)
    tt, yy = t[start:], y[start:].astype(float)
    rng = float(yy.max() - yy.min())
    if rng <= 0:
        return float("nan")
    peaks, _ = find_peaks(yy, prominence=0.3 * rng, distance=max(1, n // 40))
    if len(peaks) >= 2:
        return float(np.mean(np.diff(tt[peaks])))
    return float("nan")


class RepressilatorStochasticLab(Lab):
    """Gillespie-SSA ensemble of the repressilator network."""

    def load(self) -> None:
        # Nothing to fetch; the model is constructed in code from known kinetics.
        try:
            import gillespy2  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "gillespy2 is required; install with: pip install 'runlab[repressilator-stochastic]'"
            ) from exc

    def _derived_params(self, scale: float) -> dict[str, float]:
        t_ave = TAU_MRNA / LN2
        return {
            "n": N_HILL,
            "KM": KM_BASE / scale,
            "kd_mRNA": LN2 / TAU_MRNA,
            "kd_prot": LN2 / TAU_PROT,
            "k_tl": EFF / t_ave,
            "a_tr": (PS_A - PS_0) * 60.0 / scale,
            "a0_tr": PS_0 * 60.0 / scale,
        }

    def _build_model(self, scale: float, t_end: float, n_points: int):
        import gillespy2

        p = self._derived_params(scale)
        model = gillespy2.Model(name="StochasticRepressilator")

        params = {
            name: gillespy2.Parameter(name=name, expression=repr(val)) for name, val in p.items()
        }
        model.add_parameter(list(params.values()))

        y_init = max(1, int(round(20.0 / scale)))
        species = {}
        for name in MRNAS + PROTEINS:
            init = y_init if name == "Y" else 0
            species[name] = gillespy2.Species(name=name, initial_value=init, mode="discrete")
        model.add_species(list(species.values()))

        # Cyclic repression: X<-PZ, Y<-PX, Z<-PY.
        repressor = {"X": "PZ", "Y": "PX", "Z": "PY"}
        reactions = []
        for m in MRNAS:
            rep = repressor[m]
            # transcription (Hill repression) -- custom propensity
            reactions.append(
                gillespy2.Reaction(
                    name=f"transcribe_{m}",
                    reactants={},
                    products={species[m]: 1},
                    propensity_function=(
                        f"a0_tr + a_tr * pow(KM, n) / (pow(KM, n) + pow({rep}, n))"
                    ),
                )
            )
            # mRNA degradation -- mass action
            reactions.append(
                gillespy2.Reaction(
                    name=f"deg_{m}", reactants={species[m]: 1}, products={}, rate=params["kd_mRNA"]
                )
            )
            # translation (mRNA not consumed) -- custom propensity k_tl * mRNA
            prot = "P" + m
            reactions.append(
                gillespy2.Reaction(
                    name=f"translate_{prot}",
                    reactants={},
                    products={species[prot]: 1},
                    propensity_function=f"k_tl * {m}",
                )
            )
            # protein degradation -- mass action
            reactions.append(
                gillespy2.Reaction(
                    name=f"deg_{prot}",
                    reactants={species[prot]: 1},
                    products={},
                    rate=params["kd_prot"],
                )
            )
        model.add_reaction(reactions)
        model.timespan(np.linspace(0.0, t_end, n_points))
        return model

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from gillespy2 import NumPySSASolver

        scale = float(inputs.get("scale", 10.0))
        t_end = float(inputs.get("t_end", 600.0))
        n_points = int(inputs.get("n_points", 600))
        n_traj = int(inputs.get("n_trajectories", 50))
        seed = int(inputs.get("seed", 42))
        transient_frac = float(inputs.get("transient_frac", 0.3))

        model = self._build_model(scale, t_end, n_points)
        results = model.run(
            solver=NumPySSASolver,
            number_of_trajectories=n_traj,
            seed=seed,
        )

        t = np.asarray(results[0]["time"], dtype=float)
        # Stack ensemble: shape (n_traj, n_points) per protein.
        ensemble = {
            sp: np.vstack([np.asarray(r[sp], dtype=float) for r in results]) for sp in PROTEINS
        }

        periods = np.array(
            [_period_of(t, ensemble["PX"][i], transient_frac) for i in range(n_traj)]
        )
        good = periods[np.isfinite(periods)]
        mean_period = float(np.mean(good)) if good.size else float("nan")
        cv_period = float(np.std(good) / np.mean(good)) if good.size > 1 else float("nan")

        outputs: dict[str, Any] = {"t": t, "n_trajectories": n_traj, "scale": scale}
        for sp in PROTEINS:
            outputs[f"{sp}_mean"] = ensemble[sp].mean(axis=0)
            outputs[f"{sp}_std"] = ensemble[sp].std(axis=0)
        # Keep a few raw PX trajectories for the spaghetti plot.
        for i in range(min(5, n_traj)):
            outputs[f"PX_traj{i}"] = ensemble["PX"][i]
        outputs["_ensemble_PX"] = ensemble["PX"]  # used by figure (not serialized as CSV)
        outputs["features"] = {
            "mean_period": mean_period,
            "cv_period": cv_period,
            "n_oscillating": int(good.size),
        }
        return outputs

    def validation_payload(self, outputs: dict[str, Any]) -> Any:
        # Compare the two ensemble statistics named in the manifest.
        f = outputs["features"]
        return {"mean_period": f["mean_period"], "cv_period": f["cv_period"]}

    def figure(self, inputs: dict[str, Any], outputs: dict[str, Any]):
        import matplotlib.pyplot as plt

        t = np.asarray(outputs["t"], dtype=float)
        ens = outputs.get("_ensemble_PX")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if ens is not None:
            for i in range(min(12, ens.shape[0])):
                ax.plot(t, ens[i], color="#1f77b4", alpha=0.18, lw=0.8)
        mean = np.asarray(outputs["PX_mean"], dtype=float)
        ax.plot(t, mean, color="#d62728", lw=2.2, label="ensemble mean PX")
        f = outputs["features"]
        ax.set_xlabel("time (min)")
        ax.set_ylabel("PX copies")
        title = f"Stochastic repressilator (SSA, {outputs['n_trajectories']} trajectories)"
        if f["mean_period"] == f["mean_period"]:
            title += f"\nmean period={f['mean_period']:.1f} min, CV={f['cv_period']:.3f}"
        ax.set_title(title)
        ax.legend(loc="upper right")
        fig.tight_layout()
        return fig

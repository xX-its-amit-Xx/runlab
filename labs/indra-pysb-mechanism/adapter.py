# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Adapter for the INDRA -> PySB mechanistic lab.

A small, well-understood signalling motif -- the MAPK phosphorylation cascade
RAF -> MEK -> ERK -> RSK -- is encoded as hard-coded INDRA Statements (no live
literature reading, so CI stays deterministic). INDRA's PysbAssembler turns the
statements into an executable PySB rule-based model; BioNetGen expands it to a
reaction network; we simulate the ODEs with SciPy and export the assembled model
to SBML. This demonstrates "literature-derived mechanism -> runnable model".

Validation metric is ``relative_l2`` on the concatenated phospho-observable
time-courses (MEK-p, ERK-p, RSK-p) vs a committed golden run.
"""

from __future__ import annotations

import glob
import os
import sys
import sysconfig
from typing import Any

import numpy as np

from runlab.core import Lab

CASCADE = ["RAF", "MEK", "ERK", "RSK"]
PHOSPHO_OBS = ["MEK_p", "ERK_p", "RSK_p"]


def configure_bng() -> str | None:
    """Point PySB at the BioNetGen bundled with the ``bionetgen`` wheel.

    We set ``BNGPATH`` directly (and do not import the ``bionetgen`` Python
    package, whose top-level import is broken on modern setuptools). Returns the
    BNG directory, or None if not found.
    """
    if os.environ.get("BNGPATH") and os.path.isdir(os.environ["BNGPATH"]):
        return os.environ["BNGPATH"]
    site = sysconfig.get_paths()["purelib"]
    plat = (
        "bng-win"
        if sys.platform.startswith("win")
        else ("bng-mac" if sys.platform == "darwin" else "bng-linux")
    )
    cand = os.path.join(site, "bionetgen", plat)
    if not os.path.isdir(cand):
        hits = glob.glob(os.path.join(site, "bionetgen", "**", "BNG2.pl"), recursive=True)
        cand = os.path.dirname(hits[0]) if hits else None
    if cand:
        os.environ["BNGPATH"] = cand
    return cand


def build_statements() -> list:
    """The hard-coded MAPK cascade as INDRA Statements.

    RAF phosphorylates MEK; phospho-MEK phosphorylates ERK; phospho-ERK
    phosphorylates RSK -- a canonical, textbook three-tier kinase cascade.
    """
    from indra.statements import Agent, ModCondition, Phosphorylation

    def phos_mod() -> list:
        return [ModCondition("phosphorylation")]

    raf = Agent("RAF")
    mek = Agent("MEK")
    mek_active = Agent("MEK", mods=phos_mod())
    erk = Agent("ERK")
    erk_active = Agent("ERK", mods=phos_mod())
    rsk = Agent("RSK")
    return [
        Phosphorylation(raf, mek),  # active RAF -> MEK-p
        Phosphorylation(mek_active, erk),  # MEK-p -> ERK-p
        Phosphorylation(erk_active, rsk),  # ERK-p -> RSK-p
    ]


def assemble_model(statements: list):
    """Assemble the INDRA statements into a PySB model with phospho observables."""
    from indra.assemblers.pysb import PysbAssembler
    from pysb import Observable

    pa = PysbAssembler()
    pa.add_statements(statements)
    model = pa.make_model(policies="one_step")
    # Add observables for the active (phosphorylated) form of each downstream kinase.
    for name in ("MEK", "ERK", "RSK"):
        obs = Observable(f"{name}_p", model.monomers[name](phospho="p"), _export=False)
        model.add_component(obs)
    return model


class IndraPysbLab(Lab):
    """INDRA Statements -> PySB executable model -> ODE simulation + SBML export."""

    def load(self) -> None:
        bng = configure_bng()
        if bng is None:
            raise RuntimeError(
                "BioNetGen not found; install with: pip install 'runlab[indra-pysb]' "
                "(and ensure a 'perl' interpreter is on PATH)"
            )
        from pysb.bng import generate_equations

        self.statements = build_statements()
        self.model = assemble_model(self.statements)
        generate_equations(self.model, verbose=False)
        self.species_labels = [str(s) for s in self.model.species]

    def _param_overrides(self, inputs: dict[str, Any]) -> dict[str, float]:
        overrides: dict[str, float] = {}
        kf = inputs.get("kf")
        if kf is not None:
            for p in self.model.parameters:
                if p.name.startswith("kf_"):
                    overrides[p.name] = float(kf)
        init_amount = inputs.get("init_amount")
        if init_amount is not None:
            for p in self.model.parameters:
                if p.name.endswith("_0"):
                    overrides[p.name] = float(init_amount)
        return overrides

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from pysb.export import export
        from pysb.simulator import ScipyOdeSimulator

        t_end = float(inputs.get("t_end", 2000.0))
        n_points = int(inputs.get("n_points", 400))
        tspan = np.linspace(0.0, t_end, n_points)

        overrides = self._param_overrides(inputs)
        sim = ScipyOdeSimulator(self.model, tspan=tspan, compiler="python")
        res = sim.run(param_values=overrides or None)

        outputs: dict[str, Any] = {"t": tspan}
        for obs in PHOSPHO_OBS:
            outputs[obs] = np.asarray(res.observables[obs], dtype=float)
        species = np.asarray(res.species, dtype=float)  # (n_points, n_species)
        outputs["_species"] = species

        # Export the assembled model to SBML and persist it as a committed artifact.
        sbml_text = export(self.model, "sbml")
        sbml_path = self.lab_dir / "model" / "assembled_model.sbml"
        sbml_path.parent.mkdir(parents=True, exist_ok=True)
        sbml_path.write_text(sbml_text, encoding="utf-8")
        outputs["sbml_file"] = str(sbml_path.relative_to(self.lab_dir))
        outputs["n_species"] = int(species.shape[1])
        outputs["n_reactions"] = int(len(self.model.reactions))
        return outputs

    def validation_payload(self, outputs: dict[str, Any]) -> Any:
        # Concatenated phospho-observable trajectories: a deterministic ODE signal.
        return np.concatenate([np.asarray(outputs[o], dtype=float) for o in PHOSPHO_OBS])

    def figure(self, inputs: dict[str, Any], outputs: dict[str, Any]):
        import matplotlib.pyplot as plt

        t = np.asarray(outputs["t"], dtype=float)
        colors = {"MEK_p": "#1f77b4", "ERK_p": "#ff7f0e", "RSK_p": "#2ca02c"}
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for obs in PHOSPHO_OBS:
            ax.plot(t, np.asarray(outputs[obs], dtype=float), label=obs, color=colors[obs], lw=2)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("phosphorylated molecules")
        ax.set_title("MAPK cascade (INDRA -> PySB -> ODE)\nRAF -> MEK -> ERK -> RSK")
        ax.legend(loc="lower right")
        fig.tight_layout()
        return fig

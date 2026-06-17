# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Minimal Streamlit "Hub" UI: pick a lab, set inputs, run it, see the figure.

Run:  pip install streamlit && streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from runlab.core import discover_labs, load_lab, run_lab, validate_lab
from runlab.manifest import coerce_value

st.set_page_config(page_title="RunLab Hub", page_icon="🧬", layout="wide")
st.title("🧬 RunLab Hub")
st.caption("Run published biology models through one standardized interface and validate them.")

labs = {k: v for k, v in discover_labs().items() if v.ok}
if not labs:
    st.error("No labs found. Run from the repo root or set RUNLAB_LABS_DIR.")
    st.stop()

lab_id = st.sidebar.selectbox("Lab", sorted(labs))
info = labs[lab_id]
m = info.manifest

st.sidebar.markdown(f"**{m.title}**")
st.sidebar.markdown(f"`{m.model_class.value}`  ·  {m.source.short()}")
st.sidebar.markdown(f"Validation: `{m.validation.metric.value}` ≤ {m.validation.tolerance:g}")

st.subheader("Manifest")
with st.expander("Provenance & I/O schema", expanded=False):
    st.code(load_lab(lab_id).describe(), language="text")

# Build input widgets from the manifest.
st.subheader("Inputs")
overrides: dict[str, object] = {}
cols = st.columns(max(1, min(3, len(m.inputs) or 1)))
for i, p in enumerate(m.inputs):
    with cols[i % len(cols)]:
        if p.type in ("float", "int"):
            default = p.default if p.default is not None else 0
            val = st.number_input(p.name, value=float(default), help=p.description)
            overrides[p.name] = int(val) if p.type == "int" else float(val)
        elif p.type == "bool":
            overrides[p.name] = st.checkbox(p.name, value=bool(p.default), help=p.description)
        elif p.type.startswith("list["):
            raw = st.text_input(p.name, value="", help=(p.description or "") + " (comma-separated)")
            if raw.strip():
                overrides[p.name] = coerce_value(p.type, raw)
        else:
            raw = st.text_input(p.name, value=str(p.default or ""), help=p.description)
            if raw.strip():
                overrides[p.name] = raw

c1, c2 = st.columns(2)
if c1.button("▶ Run", type="primary"):
    with st.spinner("Running model..."):
        lab = load_lab(lab_id)
        out = run_lab(lab, overrides)
        merged = lab.manifest.coerce_inputs(overrides)
        fig = lab.figure(merged, out)
    st.pyplot(fig)
    scalars = {
        k: v
        for k, v in out.items()
        if not k.startswith("_") and np.ndim(v) == 0 and not isinstance(v, dict)
    }
    if "features" in out:
        scalars.update({f"features.{k}": v for k, v in out["features"].items()})
    if scalars:
        st.subheader("Scalar outputs")
        st.json(
            {
                k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                for k, v in scalars.items()
            }
        )

if c2.button("✓ Validate against golden"):
    with st.spinner("Validating..."):
        report = validate_lab(load_lab(lab_id))
    if report.passed:
        st.success(f"PASS — {report.metric}: {report.detail}")
    else:
        st.error(f"{report.status()} — {report.detail or report.error}")

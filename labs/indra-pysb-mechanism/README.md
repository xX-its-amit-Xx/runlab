<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# indra-pysb-mechanism

**Literature-style mechanism → runnable model.** A canonical MAPK phosphorylation
cascade (RAF → MEK → ERK → RSK) is encoded as hard-coded **INDRA Statements**, assembled
into an executable **PySB** model, expanded to a reaction network by **BioNetGen**,
simulated as ODEs, and exported to **SBML** — automated model packaging.

- **Tools:** INDRA (Gyori et al., 2017, *Mol. Syst. Biol.* 13:954, DOI
  [10.15252/msb.20177651](https://doi.org/10.15252/msb.20177651)); PySB (Lopez et al.,
  2013, *Mol. Syst. Biol.* 9:646); BioNetGen.
- **License:** INDRA/PySB BSD-2, BioNetGen academic; adapter & code GPL-3.0-or-later.
- **Model class:** `mechanistic`

## What it does

Three INDRA `Phosphorylation` statements encode the cascade (with activity conditions so
phosphorylation propagates):

```
1. Phosphorylation(RAF(), MEK())                       # active RAF phosphorylates MEK
2. Phosphorylation(MEK(mods: (phosphorylation)), ERK())  # phospho-MEK -> ERK
3. Phosphorylation(ERK(mods: (phosphorylation)), RSK())  # phospho-ERK -> RSK
```

INDRA's `PysbAssembler` (policy `one_step`) builds the PySB model; BioNetGen (bundled
with the `bionetgen` wheel, run via a system `perl`) generates the **7-species /
3-reaction** network; SciPy integrates the ODEs. The assembled model is exported to
`model/assembled_model.sbml`. No live literature reading is done — the mechanism is
hard-coded so CI is deterministic.

## Run it

```bash
pip install -e ".[indra-pysb]"     # also needs a 'perl' on PATH (BioNetGen)
runlab run indra-pysb-mechanism --out runs
runlab run indra-pysb-mechanism -p kf=2e-6 -p init_amount=5000
runlab validate indra-pysb-mechanism
python labs/indra-pysb-mechanism/build_model.py   # regenerate SBML + provenance
```

## Expected output

Staggered activation down the cascade (MEK-p, then ERK-p, then RSK-p). Validation uses
**`relative_l2`** (tolerance `1e-3`) on the concatenated phospho-observable time-courses
vs the committed golden; the deterministic ODE solve reproduces it to solver precision
(observed `relative_l2 = 0`) → **PASS**.

![MAPK cascade](examples/figure.png)

Artifacts: `model/assembled_model.sbml`, `model/statements.txt`, `model/model_summary.json`.
See also [`cookbook/04_indra_pysb_mechanism.ipynb`](../../cookbook/04_indra_pysb_mechanism.ipynb).

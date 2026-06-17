<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# repressilator-ode

Deterministic ODE simulation of the **repressilator** — the synthetic three-gene
oscillator of Elowitz & Leibler.

- **Model:** *Elowitz2000 - Repressilator*, EBI BioModels
  [BIOMD0000000012](https://www.ebi.ac.uk/biomodels/BIOMD0000000012).
- **Paper:** Elowitz, M. B. & Leibler, S. (2000). *A synthetic oscillatory network of
  transcriptional regulators.* Nature 403, 335–338. DOI:
  [10.1038/35002125](https://doi.org/10.1038/35002125).
- **License:** SBML model CC0 (BioModels); adapter & code GPL-3.0-or-later.
- **Model class:** `ode`

## What it does

`build_model.py` resolves the accession **programmatically** from the BioModels REST
search API (query `repressilator`), verifies the match against the Elowitz & Leibler
publication, downloads the SBML, and records provenance in `model/source.json`. The
adapter simulates the committed SBML with **libRoadRunner** (authoritative path) or, if
roadrunner is unavailable, integrates the standard repressilator ODEs with **SciPy**,
reading the base parameters (`ps_a, ps_0, eff, n, KM, tau_mRNA, tau_prot`) from the same
SBML. The two backends agree to ~0 relative error.

## Run it

```bash
pip install -e ".[repressilator-ode]"
runlab run repressilator-ode --out runs            # writes CSVs + figure.png
runlab run repressilator-ode -p t_end=1500 -p n_points=3000
runlab validate repressilator-ode                  # feature_match vs golden
```

## Expected output

Sustained oscillations of the three repressor proteins. Validation uses
`feature_match` (tolerance 0.10) on the **period** and **amplitude** of PX:

| feature   | golden value |
|-----------|--------------|
| period    | **125.19 min** |
| amplitude | **2318.6 copies** |

`runlab validate repressilator-ode` → **PASS** (max relative feature error ≈ 0).

![repressilator ODE](examples/figure.png)

See also the executed notebook
[`cookbook/01_repressilator_ode.ipynb`](../../cookbook/01_repressilator_ode.ipynb).

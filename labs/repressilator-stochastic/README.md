<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# repressilator-stochastic

The **same biology as [`repressilator-ode`](../repressilator-ode/), seen
stochastically** — a *distribution* of noisy trajectories rather than a single smooth
curve.

- **Model:** the repressilator network (topology/kinetics from BioModels
  [BIOMD0000000012](https://www.ebi.ac.uk/biomodels/BIOMD0000000012)), re-implemented in
  **GillesPy2** and simulated with the exact **Gillespie SSA**.
- **Papers:** Elowitz & Leibler (2000), DOI
  [10.1038/35002125](https://doi.org/10.1038/35002125); Gillespie, D. T. (1977),
  *Exact stochastic simulation of coupled chemical reactions*, J. Phys. Chem. 81, 2340.
- **License:** topology CC0 (BioModels); adapter & code GPL-3.0-or-later.
- **Model class:** `stochastic`

## What it does

The three genes and their mRNAs/proteins are encoded as discrete GillesPy2 reactions
with Hill-repression custom propensities — the same kinetics as the ODE lab. Copy
numbers are reduced by a system-size factor `scale = 4` (production rates and `KM`
divided by `scale`) so the SSA is tractable in pure Python *and* intrinsic noise is
visible; this leaves the continuum dynamics invariant. We run **50 trajectories** with a
fixed seed (reproducible bit-for-bit).

## Run it

```bash
pip install -e ".[repressilator-stochastic]"
runlab run repressilator-stochastic --out runs
runlab run repressilator-stochastic -p n_trajectories=100 -p t_end=1500
runlab validate repressilator-stochastic
```

## Expected output

An ensemble of stochastic PX trajectories about the ensemble mean. Validation uses
`feature_match` (tolerance 0.10) on the **ensemble mean period** and the **coefficient
of variation (CV)** of the period across trajectories:

| feature      | golden value |
|--------------|--------------|
| mean_period  | **164.06 min** |
| cv_period    | **0.169** |

Note the stochastic mean period (~164 min) is genuinely longer than the deterministic
125 min — a known consequence of molecular noise — with substantial cell-to-cell
variability. `runlab validate repressilator-stochastic` → **PASS**.

![stochastic repressilator](examples/figure.png)

See also [`cookbook/02_repressilator_stochastic.ipynb`](../../cookbook/02_repressilator_stochastic.ipynb).

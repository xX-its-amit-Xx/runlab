<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# RunLab

[![CI](https://github.com/OWNER/runlab/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/runlab/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

**Package published biology models into standardized, runnable, validated *labs*.**

Reproducing a published computational-biology model usually means reverse-engineering the
original authors' environment: undocumented dependencies, lost parameters, a figure you
can't regenerate. RunLab fixes this by wrapping each model as a **lab** — a self-contained
folder with a schema-validated manifest, a uniform adapter, committed golden outputs, and a
pinned environment. Clone the repo and:

```bash
runlab list                         # see every lab
runlab run repressilator-ode        # reproduce a result + figure
runlab validate --all               # check every lab against its golden output (CI gate)
```

No reverse-engineering: every lab declares its provenance, its typed inputs/outputs, and
*how to know it's correct* (a metric + tolerance against committed reference output).

---

## Reference labs

All four are real published models, run for real, and validated in CI:

| Lab | Class | Model / data | Metric (tolerance) | Result | Cookbook output |
|-----|-------|--------------|--------------------|--------|-----------------|
| [`repressilator-ode`](labs/repressilator-ode/) | ode | Elowitz & Leibler repressilator, BioModels **BIOMD0000000012** (resolved via the BioModels API at build time) | `feature_match` (0.10) on period & amplitude | ✅ period 125.19 min, amp 2318.6 | [figure](cookbook/outputs/repressilator-ode/figure.png) · [validation](cookbook/outputs/repressilator-ode/validation.json) |
| [`repressilator-stochastic`](labs/repressilator-stochastic/) | stochastic | Same network in GillesPy2, Gillespie SSA, 50 trajectories | `feature_match` (0.10) on mean period & CV | ✅ mean period 164.06 min, CV 0.169 | [figure](cookbook/outputs/repressilator-stochastic/figure.png) · [validation](cookbook/outputs/repressilator-stochastic/validation.json) |
| [`solubility-onnx`](labs/solubility-onnx/) | ml | ESOL/Delaney solubility, RandomForest → ONNX | `prediction_parity` (1e-4) ONNX vs sklearn | ✅ max Δ 1.6e-6 (RMSE 1.146, R² 0.749) | [figure](cookbook/outputs/solubility-onnx/figure.png) · [validation](cookbook/outputs/solubility-onnx/validation.json) |
| [`indra-pysb-mechanism`](labs/indra-pysb-mechanism/) | mechanistic | MAPK cascade: INDRA → PySB → ODE → SBML | `relative_l2` (1e-3) on time-courses | ✅ relative_l2 = 0 (7 species, 3 reactions) | [figure](cookbook/outputs/indra-pysb-mechanism/figure.png) · [validation](cookbook/outputs/indra-pysb-mechanism/validation.json) |

The [cookbook](cookbook/) notebooks were executed for real; their figures, CSVs, and
validation JSON are committed under [`cookbook/outputs/`](cookbook/outputs/).

---

## What a lab is

A lab is a self-contained folder discovered by RunLab (any directory under `labs/`
containing a `manifest.yaml`):

```
labs/<id>/
├── manifest.yaml          # metadata + the runtime/validation contract (pydantic-validated)
├── adapter.py             # implements the uniform Lab base class
├── build_model.py         # (optional) fetch/train + (re)generate committed artifacts
├── model/                 # committed model artifacts (SBML / ONNX / params)
├── golden/golden.json     # committed reference output for validation
├── examples/              # input.json + committed expected outputs (CSV/JSON) + figure.png
├── environment/           # conda-lock.yml + Dockerfile (pinned, reproducible env)
└── README.md              # the model, paper + DOI, license, how to run, expected figure
```

### The manifest schema

Validated by [`runlab/manifest.py`](runlab/manifest.py) (pydantic, **strict** — unknown
keys are rejected):

| Field | Type | Meaning |
|-------|------|---------|
| `id`, `title`, `description` | str | identity |
| `model_class` | enum | `ode` \| `stochastic` \| `ml` \| `mechanistic` |
| `source` | `{citation, doi, url, license}` | where the model was published |
| `provenance` | str | where the model and parameters came from |
| `inputs` | list of `{name, type, default, description}` | typed parameters |
| `outputs` | list of `{name, type, description}` | named outputs |
| `validation` | `{golden, metric, tolerance, notes}` | how to check correctness |
| `environment` | `{conda_lock, dockerfile}` | pinned env (paths relative to the lab) |
| `entrypoint` | `"module:Callable"` | the adapter class |

`metric` ∈ `{rmse, relative_l2, feature_match, prediction_parity}` (see
[`runlab/metrics.py`](runlab/metrics.py)). Input `type` ∈ `{float, int, str, bool,
list[float], list[int], list[str], array, dict, path}`.

### The uniform interface

Every adapter subclasses [`runlab.core.Lab`](runlab/core.py):

```python
class Lab(ABC):
    manifest: Manifest
    @abstractmethod
    def load(self) -> None: ...                 # acquire/parse the model
    @abstractmethod
    def run(self, inputs: dict) -> dict: ...     # named outputs (numpy arrays / scalars)
    def describe(self) -> str: ...               # human-readable summary from the manifest
    def validation_payload(self, outputs) -> Any # what to compare to golden (override)
    def figure(self, inputs, outputs)            # matplotlib Figure (override)
```

The framework discovers labs, validates each manifest, imports the adapter via
`entrypoint`, and orchestrates run/validate. Stochastic/ML labs use fixed seeds so CI is
reproducible.

---

## Install

```bash
git clone https://github.com/OWNER/runlab && cd runlab
pip install -e .                      # framework core
pip install -e ".[all]"               # + every lab's runtime deps (run/validate all)
pip install -e ".[repressilator-ode]" # or just one lab's deps
```

Per-lab pinned environments live in `labs/<id>/environment/` (a `conda-lock.yml` and a
`Dockerfile`):

```bash
runlab env solubility-onnx               # print the pinned environment
runlab env solubility-onnx --build-docker  # build the lab's Docker image
conda env create -f labs/solubility-onnx/environment/conda-lock.yml
```

> The `indra-pysb-mechanism` lab needs a `perl` interpreter on PATH (for the bundled
> BioNetGen). `libroadrunner`/`onnxruntime` need OpenMP (`libgomp1` on Debian/Ubuntu).

## Quickstart

```bash
runlab list                                    # table: id, class, source, validation
runlab describe repressilator-ode              # manifest + provenance + I/O schema
runlab run repressilator-ode --out runs        # writes CSV/JSON + figure.png to runs/<id>/
runlab run solubility-onnx -p smiles='["CCO","c1ccccc1"]'
runlab validate repressilator-ode              # PASS/FAIL + numeric diff
runlab validate --all                          # validate every lab; nonzero exit on failure
```

---

## Add your own lab

1. `cp -r labs/_template labs/my-lab`, rename the `.template` files.
2. Fill in `manifest.yaml` (the pydantic schema rejects mistakes early).
3. Implement `load()` and `run()` in `adapter.py`; pick the comparable quantity in
   `validation_payload()` to match your metric.
4. Generate the golden output from a canonical run:
   `python scripts/make_golden.py my-lab` (solubility-style labs write golden in their own
   `build_model.py`).
5. Add `examples/input.json`, then `python scripts/make_example.py my-lab`.
6. Author `environment/conda-lock.yml` + `Dockerfile` (or extend `scripts/gen_env_files.py`).
7. `runlab validate my-lab` → expect `PASS`. It now shows in `runlab list` and is covered
   by `runlab validate --all` in CI.

See [`labs/_template/README.md`](labs/_template/README.md).

---

## MCP server (agent-callable labs)

RunLab ships a [Model Context Protocol](https://modelcontextprotocol.io) server exposing
`list_labs()`, `describe_lab(id)`, `run_lab(id, inputs)`, and `validate_lab(id)`.

```bash
pip install -e ".[mcp]"
runlab serve        # stdio transport
```

Register it with **Claude Code**:

```bash
claude mcp add runlab -- runlab serve
```

…or add it to a Claude Desktop / `claude_desktop_config.json` `mcpServers` block:

```json
{
  "mcpServers": {
    "runlab": { "command": "runlab", "args": ["serve"] }
  }
}
```

An agent can then discover labs, inspect their provenance, run them, and validate results.

---

## Pipeline integrations

Thin wrappers so a lab drops into existing tooling (see [`integrations/`](integrations/)):

```bash
snakemake -s integrations/Snakefile --cores 4     # run + validate every lab
nextflow run integrations/main.nf                 # same, as Nextflow processes
pip install -e ".[app]" && streamlit run app.py   # minimal browser "Hub"
```

---

## Project layout

```
runlab/        framework: core.py (Lab ABC, discovery, orchestration), manifest.py
               (pydantic schema), metrics.py, cli.py (Typer), mcp_server.py
labs/          the four reference labs (+ _template/)
cookbook/      executed notebooks + committed outputs/ (figures, CSVs, validation JSON)
scripts/       make_golden.py, make_example.py, build_cookbook.py, gen_env_files.py
tests/         test_manifest.py, test_core.py, test_labs.py (parametrized over labs)
integrations/  Snakefile, main.nf
.github/       CI workflow (lint + runlab validate --all + pytest)
```

## Engineering

Type-hinted throughout; pydantic-validated manifests; `ruff` + `black` clean; fixed seeds
for stochastic/ML labs; clear errors when an env or golden file is missing. CI runs
`runlab validate --all` and `pytest` on every push against a pinned lock
([`requirements-lock.txt`](requirements-lock.txt)).

## License

GNU General Public License v3.0 or later — see [LICENSE](LICENSE). Source files carry
`SPDX-License-Identifier: GPL-3.0-or-later`. Wrapped models retain their upstream licenses
(noted per lab); committed datasets/SBML are redistributed under their original terms.

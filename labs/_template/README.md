<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Lab template

Scaffold for a new RunLab lab. Copy this directory, then fill it in.

```
my-lab/
├── manifest.yaml        # from manifest.yaml.template (the contract)
├── adapter.py           # from adapter.py.template (implements runlab.core.Lab)
├── build_model.py       # (optional) fetch/train + (re)generate committed artifacts
├── model/               # committed model artifacts (SBML, ONNX, params, ...)
├── golden/golden.json   # committed reference output for validation
├── examples/            # input.json + committed expected outputs + figure.png
├── environment/         # conda-lock.yml + Dockerfile (pinned env)
└── README.md            # model, paper + DOI, license, how to run, figure
```

## Steps

1. `cp -r labs/_template labs/my-lab` and rename the `.template` files
   (`manifest.yaml.template` → `manifest.yaml`, `adapter.py.template` → `adapter.py`).
2. Fill in `manifest.yaml` (the schema is enforced by pydantic; unknown keys are rejected).
3. Implement `load()` and `run()` in `adapter.py`. Choose the comparable quantity in
   `validation_payload()` to match your `validation.metric`.
4. Produce the golden file from a canonical run:
   `python scripts/make_golden.py my-lab` (or write `golden/golden.json` by hand).
5. Produce the example: add `examples/input.json`, then
   `python scripts/make_example.py my-lab`.
6. Generate the pinned env files (edit `scripts/gen_env_files.py` to add your lab) or
   author `environment/conda-lock.yml` + `Dockerfile` by hand.
7. Validate: `runlab validate my-lab` → expect `PASS`.

`runlab list` will now show your lab, and `runlab validate --all` (CI) will include it.

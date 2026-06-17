# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Generate per-lab pinned environment files (conda env + Dockerfile).

The conda-lock.yml files are hand-pinned conda environments (python 3.12 +
pip-installed, version-pinned dependencies matching the validated build). They
reproduce a single lab in isolation; regenerate a true multi-platform locked
file with `conda-lock` if desired. Dockerfiles build a minimal runtime image for
one lab (build context = repo root).

Run:  python scripts/gen_env_files.py
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CORE = [
    "numpy==2.4.6",
    "pandas==3.0.3",
    "matplotlib==3.11.0",
    "pydantic==2.13.4",
    "typer==0.26.7",
    "rich==15.0.0",
    "pyyaml==6.0.3",
    "requests==2.34.2",
]

LABS = {
    "repressilator-ode": {
        "extra": "repressilator-ode",
        "pip": ["libroadrunner==2.9.2", "python-libsbml==5.21.1", "scipy==1.17.1"],
        "apt": ["libgomp1"],
        "conda": [],
    },
    "repressilator-stochastic": {
        "extra": "repressilator-stochastic",
        "pip": ["gillespy2==1.8.3", "scipy==1.17.1"],
        "apt": [],
        "conda": [],
    },
    "solubility-onnx": {
        "extra": "solubility-onnx",
        "pip": ["onnxruntime==1.27.0", "rdkit==2026.3.3"],
        "apt": ["libgomp1", "libxrender1", "libxext6"],
        "conda": [],
    },
    "indra-pysb-mechanism": {
        "extra": "indra-pysb",
        "pip": [
            "pysb==1.17.0",
            "bionetgen==0.8.6",
            "indra==1.24.0",
            "sympy==1.11.1",
            "scipy==1.17.1",
            "setuptools>=68",
        ],
        "apt": ["perl"],
        "conda": ["perl"],
    },
}


def conda_yaml(lab_id: str, spec: dict) -> str:
    pip_pkgs = spec["pip"] + CORE
    lines = [
        f"# Pinned conda environment for the RunLab '{lab_id}' lab.",
        "# Hand-authored + version-pinned (python 3.12). For a true multi-platform",
        "# locked file, run: conda-lock -f this-file. Create with:",
        f"#   conda env create -f labs/{lab_id}/environment/conda-lock.yml",
        f"name: runlab-{lab_id}",
        "channels:",
        "  - conda-forge",
        "dependencies:",
        "  - python=3.12",
        "  - pip",
    ]
    for c in spec["conda"]:
        lines.append(f"  - {c}")
    lines.append("  - pip:")
    for p in pip_pkgs:
        lines.append(f"      - {p}")
    lines.append(f"      - --editable .[{spec['extra']}]  # installs runlab from the repo root")
    return "\n".join(lines) + "\n"


def dockerfile(lab_id: str, spec: dict) -> str:
    apt = spec["apt"]
    apt_line = ""
    if apt:
        apt_line = (
            "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
            f"        {' '.join(apt)} \\\n"
            "    && rm -rf /var/lib/apt/lists/*\n"
        )
    return f"""# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal runtime image for the RunLab '{lab_id}' lab.
# Build from the REPO ROOT, e.g.:
#   docker build -f labs/{lab_id}/environment/Dockerfile -t runlab-{lab_id} .
# or: runlab env {lab_id} --build-docker
FROM python:3.12-slim

{apt_line}WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip \\
    && pip install -c requirements-lock.txt -e ".[{spec['extra']}]"

ENV RUNLAB_LABS_DIR=/app/labs
ENTRYPOINT ["runlab"]
CMD ["validate", "{lab_id}"]
"""


def main() -> int:
    for lab_id, spec in LABS.items():
        env_dir = REPO / "labs" / lab_id / "environment"
        env_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / "conda-lock.yml").write_text(conda_yaml(lab_id, spec), encoding="utf-8")
        (env_dir / "Dockerfile").write_text(dockerfile(lab_id, spec), encoding="utf-8")
        print(f"[env] wrote {env_dir / 'conda-lock.yml'} and Dockerfile")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""The uniform interface and orchestration layer.

This module defines the :class:`Lab` abstract base class that every lab adapter
implements, plus the framework machinery that discovers labs, imports their
adapters via the manifest ``entrypoint``, runs them, and validates their output
against the committed golden reference using the manifest metric + tolerance.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from runlab import metrics
from runlab.manifest import Manifest, load_manifest

MANIFEST_NAME = "manifest.yaml"


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs so stochastic/ML labs are reproducible in CI."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------- #
# The uniform Lab interface
# --------------------------------------------------------------------------- #
class Lab(ABC):
    """Uniform interface every packaged model implements.

    A concrete adapter subclasses :class:`Lab`, is pointed at by the manifest
    ``entrypoint`` (``module:ClassName``), and is constructed with the validated
    manifest and the absolute path to its lab directory.
    """

    def __init__(self, manifest: Manifest, lab_dir: str | Path) -> None:
        self.manifest = manifest
        self.lab_dir = Path(lab_dir)

    # -- required ---------------------------------------------------------- #
    @abstractmethod
    def load(self) -> None:
        """Acquire/parse the model and any artifacts (called once before run)."""

    @abstractmethod
    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the model and return named outputs (numpy arrays / scalars)."""

    # -- provided ---------------------------------------------------------- #
    def describe(self) -> str:
        """Human-readable summary built from the manifest."""
        m = self.manifest
        lines = [
            f"{m.id}  -  {m.title}",
            "=" * max(8, len(m.id) + len(m.title) + 5),
            "",
            m.description.strip(),
            "",
            f"model_class : {m.model_class.value}",
            f"source      : {m.source.short()}",
            f"license     : {m.source.license}",
        ]
        if m.source.url:
            lines.append(f"url         : {m.source.url}")
        lines += ["", "provenance:", "  " + m.provenance.strip().replace("\n", "\n  "), ""]
        if m.inputs:
            lines.append("inputs:")
            for p in m.inputs:
                d = f" = {p.default!r}" if p.default is not None else ""
                desc = f"  # {p.description}" if p.description else ""
                lines.append(f"  - {p.name}: {p.type}{d}{desc}")
        if m.outputs:
            lines.append("outputs:")
            for o in m.outputs:
                desc = f"  # {o.description}" if o.description else ""
                lines.append(f"  - {o.name}: {o.type}{desc}")
        v = m.validation
        lines += [
            "",
            "validation:",
            f"  golden    : {v.golden}",
            f"  metric    : {v.metric.value}",
            f"  tolerance : {v.tolerance:g}",
        ]
        if v.notes:
            lines.append(f"  notes     : {v.notes}")
        return "\n".join(lines)

    def validation_payload(self, outputs: dict[str, Any]) -> Any:
        """Map run ``outputs`` to the object compared against the golden file.

        Default: the ``"validation"`` output if present, else the whole dict.
        Adapters override this to derive features (e.g. period/amplitude) or to
        select the array to compare.
        """
        return outputs.get("validation", outputs)

    def figure(self, inputs: dict[str, Any], outputs: dict[str, Any]):
        """Return a matplotlib ``Figure`` visualising a run.

        The default plots every 1-D numeric array against ``t``/``time`` if such
        an output exists, otherwise against the sample index. Adapters override
        for a publication-style figure.
        """
        import matplotlib.pyplot as plt

        t = None
        for key in ("t", "time"):
            if key in outputs and np.ndim(outputs[key]) == 1:
                t = np.asarray(outputs[key], dtype=float)
                break
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plotted = 0
        for name, val in outputs.items():
            if name in ("t", "time", "validation"):
                continue
            arr = np.asarray(val, dtype=float) if np.ndim(val) >= 1 else None
            if arr is None or arr.ndim != 1:
                continue
            x = t if (t is not None and len(t) == len(arr)) else np.arange(len(arr))
            ax.plot(x, arr, label=name)
            plotted += 1
        ax.set_xlabel("time" if t is not None else "index")
        ax.set_ylabel("value")
        ax.set_title(f"{self.manifest.id}")
        if plotted:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        return fig


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
@dataclass
class LabInfo:
    """Lightweight record of a discovered lab (manifest parsed, adapter not yet)."""

    id: str
    dir: Path
    manifest: Manifest | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.manifest is not None and self.error is None


def default_labs_dir() -> Path:
    """Resolve the labs directory: env var, editable-install repo, then CWD."""
    env = os.environ.get("RUNLAB_LABS_DIR")
    if env:
        return Path(env)
    repo_labs = Path(__file__).resolve().parent.parent / "labs"
    if repo_labs.is_dir():
        return repo_labs
    return Path.cwd() / "labs"


def discover_labs(labs_dir: str | Path | None = None) -> dict[str, LabInfo]:
    """Find every directory under ``labs_dir`` that contains a ``manifest.yaml``.

    Each manifest is parsed and validated; parse/validation errors are captured
    on the :class:`LabInfo` rather than raised, so ``runlab list`` can show a
    broken lab instead of crashing.
    """
    base = Path(labs_dir) if labs_dir else default_labs_dir()
    found: dict[str, LabInfo] = {}
    if not base.is_dir():
        return found
    for manifest_path in sorted(base.glob("**/" + MANIFEST_NAME)):
        lab_dir = manifest_path.parent
        try:
            manifest = load_manifest(manifest_path)
            info = LabInfo(id=manifest.id, dir=lab_dir, manifest=manifest)
        except Exception as exc:  # noqa: BLE001 - report, don't crash discovery
            info = LabInfo(id=lab_dir.name, dir=lab_dir, manifest=None, error=str(exc))
        if info.id in found:
            existing = found[info.id]
            info.error = (info.error or "") + (f" duplicate id; also defined at {existing.dir}")
        found[info.id] = info
    return found


def _resolve(id_or_path: str, labs_dir: str | Path | None) -> LabInfo:
    p = Path(id_or_path)
    if (p / MANIFEST_NAME).exists():
        manifest = load_manifest(p / MANIFEST_NAME)
        return LabInfo(id=manifest.id, dir=p, manifest=manifest)
    labs = discover_labs(labs_dir)
    if id_or_path not in labs:
        raise KeyError(f"lab {id_or_path!r} not found; available: {sorted(labs)}")
    info = labs[id_or_path]
    if not info.ok:
        raise ValueError(f"lab {id_or_path!r} has an invalid manifest: {info.error}")
    return info


def import_entrypoint(lab_dir: Path, entrypoint: str):
    """Import ``module:Callable`` where ``module`` is a file under ``lab_dir``."""
    mod_name, _, attr = entrypoint.partition(":")
    mod_file = lab_dir / (mod_name.replace(".", "/") + ".py")
    if not mod_file.exists():
        raise FileNotFoundError(
            f"adapter module {mod_file} for entrypoint {entrypoint!r} not found"
        )
    unique = f"runlab_lab_{lab_dir.name}_{mod_name}".replace("-", "_")
    spec = importlib.util.spec_from_file_location(unique, mod_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create import spec for {mod_file}")
    module = importlib.util.module_from_spec(spec)
    # Make the lab dir importable for any sibling helper modules.
    if str(lab_dir) not in sys.path:
        sys.path.insert(0, str(lab_dir))
    sys.modules[unique] = module
    spec.loader.exec_module(module)
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise ImportError(f"adapter module {mod_file} has no attribute {attr!r}") from exc


def load_lab(id_or_path: str, labs_dir: str | Path | None = None) -> Lab:
    """Resolve, import, instantiate and ``load()`` a lab by id or directory."""
    info = _resolve(id_or_path, labs_dir)
    assert info.manifest is not None
    cls = import_entrypoint(info.dir, info.manifest.entrypoint)
    if not (isinstance(cls, type) and issubclass(cls, Lab)):
        raise TypeError(f"entrypoint {info.manifest.entrypoint!r} must point at a Lab subclass")
    lab = cls(manifest=info.manifest, lab_dir=info.dir)
    lab.load()
    return lab


# --------------------------------------------------------------------------- #
# Run + validate
# --------------------------------------------------------------------------- #
def run_lab(
    lab: Lab,
    inputs: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Coerce inputs against the manifest, seed RNGs, and run the lab."""
    merged = lab.manifest.coerce_inputs(inputs or {})
    effective_seed = seed
    if effective_seed is None and merged.get("seed") is not None:
        effective_seed = int(merged["seed"])
    if effective_seed is not None:
        set_seed(effective_seed)
    return lab.run(merged)


@dataclass
class ValidationReport:
    """Result of validating a lab against its golden output."""

    lab_id: str
    metric: str
    tolerance: float
    passed: bool
    value: float
    detail: str
    error: str | None = None

    def status(self) -> str:
        if self.error:
            return "ERROR"
        return "PASS" if self.passed else "FAIL"


def load_golden(lab: Lab) -> dict[str, Any]:
    """Load and parse the golden JSON declared in the manifest."""
    golden_path = lab.lab_dir / lab.manifest.validation.golden
    if not golden_path.exists():
        raise FileNotFoundError(f"golden file for {lab.manifest.id} not found at {golden_path}")
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"golden file {golden_path} must be a JSON object")
    return data


def validate_lab(
    lab: Lab,
    inputs: dict[str, Any] | None = None,
    seed: int | None = None,
) -> ValidationReport:
    """Run the lab and compare its payload to the golden file via the manifest metric."""
    m = lab.manifest
    metric_name = m.validation.metric.value
    tol = m.validation.tolerance
    try:
        golden = load_golden(lab)
        outputs = run_lab(lab, inputs, seed=seed)
        payload = lab.validation_payload(outputs)
        if metric_name in metrics.FEATURE_METRICS:
            reference = golden.get("features", golden)
            result = metrics.FEATURE_METRICS[metric_name](payload, reference, tol)
        else:
            reference = golden.get("array", golden.get("values"))
            if reference is None:
                raise ValueError(
                    f"golden file for {m.id} lacks an 'array'/'values' key required "
                    f"by metric {metric_name!r}"
                )
            result = metrics.ARRAY_METRICS[metric_name](payload, reference, tol)
    except Exception as exc:  # noqa: BLE001 - surface as ERROR report
        return ValidationReport(
            lab_id=m.id,
            metric=metric_name,
            tolerance=tol,
            passed=False,
            value=float("nan"),
            detail="",
            error=f"{type(exc).__name__}: {exc}",
        )
    return ValidationReport(
        lab_id=m.id,
        metric=metric_name,
        tolerance=tol,
        passed=bool(result.passed),
        value=float(result.value),
        detail=result.detail,
    )


# --------------------------------------------------------------------------- #
# Output serialisation
# --------------------------------------------------------------------------- #
_INLINE_ARRAY_LIMIT = 5000


def _jsonify(obj: Any) -> Any:
    """Recursively convert numpy types to JSON-native, capping large arrays."""
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        if obj.size <= _INLINE_ARRAY_LIMIT:
            return obj.tolist()
        return {"_array_shape": list(obj.shape), "_note": "stored as CSV alongside"}
    return obj


def write_outputs(
    out_dir: str | Path,
    lab: Lab,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    make_figure: bool = True,
) -> dict[str, Path]:
    """Write outputs (JSON + per-array CSV) and a figure to ``out_dir``.

    Returns a map of artifact name -> path written.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # Per-array CSVs (1-D and 2-D numeric outputs).
    import pandas as pd

    time_col = None
    for key in ("t", "time"):
        if key in outputs and np.ndim(outputs[key]) == 1:
            time_col = (key, np.asarray(outputs[key], dtype=float))
            break

    for name, val in outputs.items():
        if name == "validation" or name.startswith("_"):
            continue
        arr = np.asarray(val) if np.ndim(val) >= 1 else None
        if arr is None or arr.dtype.kind not in "fiu":
            continue
        if arr.ndim == 1:
            data = {}
            if time_col is not None and len(time_col[1]) == len(arr):
                data[time_col[0]] = time_col[1]
            data[name] = arr
            df = pd.DataFrame(data)
        elif arr.ndim == 2:
            df = pd.DataFrame(arr)
            if time_col is not None and len(time_col[1]) == arr.shape[0]:
                df.insert(0, time_col[0], time_col[1])
        else:
            continue
        csv_path = out / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        written[f"{name}.csv"] = csv_path

    # Structured JSON view of everything.
    payload = {
        "lab_id": lab.manifest.id,
        "inputs": _jsonify(inputs),
        "outputs": _jsonify({k: v for k, v in outputs.items() if not k.startswith("_")}),
    }
    json_path = out / "outputs.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written["outputs.json"] = json_path

    if make_figure:
        try:
            import matplotlib

            matplotlib.use("Agg")
            fig = lab.figure(inputs, outputs)
            fig_path = out / "figure.png"
            fig.savefig(fig_path, dpi=130)
            import matplotlib.pyplot as plt

            plt.close(fig)
            written["figure.png"] = fig_path
        except Exception as exc:  # noqa: BLE001 - a figure failure shouldn't lose data
            (out / "figure_error.txt").write_text(str(exc), encoding="utf-8")

    return written

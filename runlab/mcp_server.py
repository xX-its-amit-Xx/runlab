# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""A Model Context Protocol (MCP) server exposing RunLab to agents.

Tools:
    * ``list_labs()``            -> discovered labs + their validation contract.
    * ``describe_lab(lab_id)``   -> manifest, provenance and I/O schema.
    * ``run_lab(lab_id, inputs)``-> run a lab and return JSON-safe outputs.
    * ``validate_lab(lab_id)``   -> validate against golden, return PASS/FAIL + diff.

Run with ``runlab serve`` (stdio transport). Requires the ``mcp`` extra:
``pip install 'runlab[mcp]'``.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from runlab.core import (
    _jsonify,
    discover_labs,
    load_lab,
)
from runlab.core import (
    run_lab as _run_lab,
)
from runlab.core import (
    validate_lab as _validate_lab,
)

mcp = FastMCP("runlab")


@mcp.tool()
def list_labs() -> list[dict[str, Any]]:
    """List all discoverable RunLab labs and their validation contracts."""
    out: list[dict[str, Any]] = []
    for lab_id, info in sorted(discover_labs().items()):
        if info.ok:
            m = info.manifest
            out.append(
                {
                    "id": m.id,
                    "title": m.title,
                    "model_class": m.model_class.value,
                    "source": m.source.short(),
                    "metric": m.validation.metric.value,
                    "tolerance": m.validation.tolerance,
                }
            )
        else:
            out.append({"id": lab_id, "error": info.error})
    return out


@mcp.tool()
def describe_lab(lab_id: str) -> dict[str, Any]:
    """Return the manifest, provenance and I/O schema for a lab."""
    lab = load_lab(lab_id)
    m = lab.manifest
    return {
        "id": m.id,
        "title": m.title,
        "description": m.description,
        "model_class": m.model_class.value,
        "source": m.source.model_dump(),
        "provenance": m.provenance,
        "inputs": [p.model_dump() for p in m.inputs],
        "outputs": [o.model_dump() for o in m.outputs],
        "validation": m.validation.model_dump(),
        "summary": lab.describe(),
    }


@mcp.tool()
def run_lab(lab_id: str, inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run a lab with optional input overrides; return JSON-safe named outputs."""
    lab = load_lab(lab_id)
    outputs = _run_lab(lab, inputs or {})
    return {"lab_id": lab_id, "outputs": _jsonify(outputs)}


@mcp.tool()
def validate_lab(lab_id: str) -> dict[str, Any]:
    """Validate a lab against its golden reference; return PASS/FAIL and the diff."""
    lab = load_lab(lab_id)
    report = _validate_lab(lab)
    return {
        "lab_id": report.lab_id,
        "status": report.status(),
        "passed": report.passed,
        "metric": report.metric,
        "tolerance": report.tolerance,
        "value": report.value,
        "detail": report.detail,
        "error": report.error,
    }


def main() -> None:
    """Entry point used by ``runlab serve``."""
    mcp.run()


if __name__ == "__main__":
    main()

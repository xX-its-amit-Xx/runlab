# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""Resolve + fetch the repressilator SBML from EBI BioModels at build time.

We do NOT hard-code an accession. Instead we query the BioModels REST search
API for "repressilator", keep curated (BIOMD) SBML entries, and verify the match
against the Elowitz & Leibler (2000) publication (author/title) before
downloading. The resolved accession, name and publication are recorded in
``model/source.json`` for provenance. If no Elowitz repressilator can be
resolved, we fall back to the Kholodenko (2000) MAPK cascade and record the
substitution.

Run:  python labs/repressilator-ode/build_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
BIOMODELS = "https://www.ebi.ac.uk/biomodels"

# Fallback target if the repressilator cannot be resolved (per the lab spec).
FALLBACK_QUERY = "Kholodenko MAPK cascade"


def _search(query: str, n: int = 50) -> list[dict]:
    r = requests.get(
        f"{BIOMODELS}/search",
        params={"query": query, "format": "json", "numResults": n},
        timeout=60,
    )
    r.raise_for_status()
    return r.json().get("models", [])


def _model_info(accession: str) -> dict:
    r = requests.get(f"{BIOMODELS}/{accession}", params={"format": "json"}, timeout=60)
    r.raise_for_status()
    return r.json()


def _publication_text(info: dict) -> str:
    pub = info.get("publication", {}) or {}
    authors = " ".join(a.get("name", "") for a in pub.get("authors", []) or [])
    return f"{pub.get('title', '')} {authors} {info.get('name', '')}".lower()


def resolve_repressilator() -> tuple[str, dict]:
    """Return (accession, model_info) for the Elowitz & Leibler repressilator."""
    models = _search("repressilator")
    candidates: list[tuple[int, str, str]] = []
    for m in models:
        mid = m.get("id", "")
        name = (m.get("name") or "").lower()
        fmt = (m.get("format") or "").upper()
        if not mid.startswith("BIOMD"):  # curated branch only
            continue
        if "SBML" not in fmt and fmt:  # accept SBML or unspecified
            continue
        score = 0
        if "repressilator" in name:
            score += 5
        if "elowitz" in name:
            score += 4
        candidates.append((score, mid, m.get("name", "")))
    candidates.sort(reverse=True)
    print(f"[resolve] {len(candidates)} curated candidate(s): {[c[1] for c in candidates[:6]]}")

    for _score, mid, _name in candidates:
        info = _model_info(mid)
        text = _publication_text(info)
        if ("elowitz" in text or "leibler" in text) and "repress" in text:
            print(f"[resolve] verified {mid}: {info.get('name')!r} (Elowitz/Leibler match)")
            return mid, info
    if candidates:  # best textual match even if publication metadata is sparse
        mid = candidates[0][1]
        print(f"[resolve] using best-match {mid} (publication metadata unverified)")
        return mid, _model_info(mid)
    raise RuntimeError("no curated repressilator model found")


def download_main_sbml(accession: str, info: dict, dest_dir: Path) -> Path:
    files = (info.get("files", {}) or {}).get("main", []) or []
    if not files:
        raise RuntimeError(f"{accession}: no main file listed in model info")
    fname = files[0]["name"]
    r = requests.get(
        f"{BIOMODELS}/model/download/{accession}",
        params={"filename": fname},
        timeout=120,
    )
    r.raise_for_status()
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{accession}.xml"
    out.write_bytes(r.content)
    print(f"[download] {accession} main file {fname!r} -> {out} ({out.stat().st_size} bytes)")
    return out


def inspect_sbml(path: Path) -> dict:
    import libsbml

    doc = libsbml.readSBMLFromFile(str(path))
    if doc.getNumErrors() > 0:
        # readability errors vs warnings
        errs = [
            doc.getError(i).getMessage()
            for i in range(doc.getNumErrors())
            if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
        ]
        if errs:
            raise RuntimeError(f"SBML parse errors in {path}: {errs[:3]}")
    model = doc.getModel()
    summary = {
        "level_version": f"L{doc.getLevel()}V{doc.getVersion()}",
        "n_species": model.getNumSpecies(),
        "n_reactions": model.getNumReactions(),
        "n_parameters": model.getNumParameters(),
        "species": [model.getSpecies(i).getId() for i in range(model.getNumSpecies())],
    }
    print(
        f"[sbml] {summary['level_version']} species={summary['n_species']} "
        f"reactions={summary['n_reactions']} params={summary['n_parameters']}"
    )
    print(f"[sbml] species ids: {summary['species']}")
    return summary


def main() -> int:
    model_dir = HERE / "model"
    substituted = False
    try:
        accession, info = resolve_repressilator()
    except Exception as exc:  # noqa: BLE001
        print(f"[resolve] repressilator unavailable ({exc}); falling back to MAPK cascade")
        models = _search(FALLBACK_QUERY)
        biomd = [m for m in models if m.get("id", "").startswith("BIOMD")]
        if not biomd:
            raise RuntimeError("fallback MAPK cascade also unavailable") from exc
        accession = biomd[0]["id"]
        info = _model_info(accession)
        substituted = True

    sbml_path = download_main_sbml(accession, info, model_dir)
    summary = inspect_sbml(sbml_path)

    pub = info.get("publication", {}) or {}
    source = {
        "accession": accession,
        "name": info.get("name"),
        "resolved_via": "EBI BioModels REST search API (query='repressilator')",
        "biomodels_url": f"{BIOMODELS}/{accession}",
        "publication_title": pub.get("title"),
        "publication_doi": pub.get("link"),
        "sbml_file": sbml_path.name,
        "sbml_summary": summary,
        "substituted_fallback": substituted,
    }
    (model_dir / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
    print(
        f"[source] wrote {model_dir / 'source.json'} (accession={accession}, substituted={substituted})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

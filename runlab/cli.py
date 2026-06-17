# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 RunLab contributors
#
# This file is part of RunLab. See the LICENSE file at the repository root.
"""The ``runlab`` command-line interface (Typer + rich)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from runlab import __version__
from runlab.core import (
    discover_labs,
    load_lab,
    run_lab,
    validate_lab,
    write_outputs,
)

# Make output robust on legacy Windows consoles (cp1252) and when piped.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, ValueError):  # pragma: no cover - non-reconfigurable stream
        pass

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="RunLab - package published biology models into standardized, runnable labs.",
)
console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"runlab {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """RunLab CLI."""


def _validation_status(info) -> str:
    if not info.ok:
        return "[red]invalid manifest[/red]"
    v = info.manifest.validation
    return f"{v.metric.value} <= {v.tolerance:g}"


@app.command("list")
def list_labs() -> None:
    """List discovered labs: id, model_class, source, validation contract."""
    labs = discover_labs()
    if not labs:
        err_console.print(
            "[yellow]No labs found.[/yellow] Set RUNLAB_LABS_DIR or run from the repo root."
        )
        raise typer.Exit(code=0)
    table = Table(title="RunLab labs", show_lines=False)
    table.add_column("id", style="bold cyan")
    table.add_column("model_class", style="magenta")
    table.add_column("source")
    table.add_column("validation")
    for lab_id in sorted(labs):
        info = labs[lab_id]
        if info.ok:
            m = info.manifest
            src = m.source.short()
            if len(src) > 48:
                src = src[:45].rstrip() + "..."
            table.add_row(m.id, m.model_class.value, src, _validation_status(info))
        else:
            table.add_row(lab_id, "[red]?[/red]", f"[red]{info.error}[/red]", "[red]-[/red]")
    console.print(table)


@app.command()
def describe(lab_id: str = typer.Argument(..., help="Lab id or path.")) -> None:
    """Show a lab's manifest, provenance and I/O schema."""
    try:
        lab = load_lab(lab_id)
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(Panel.fit(lab.describe(), title=f"runlab describe {lab_id}", border_style="cyan"))


def _parse_params(params: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in params or []:
        if "=" not in item:
            raise typer.BadParameter(f"--param must be key=value, got {item!r}")
        key, _, value = item.partition("=")
        out[key.strip()] = value
    return out


@app.command()
def run(
    lab_id: str = typer.Argument(..., help="Lab id or path."),
    param: list[str] | None = typer.Option(
        None, "--param", "-p", help="Override an input as key=value (repeatable)."
    ),
    out: Path = typer.Option(
        Path("runs"), "--out", "-o", help="Output directory (a per-lab subfolder is created)."
    ),
    seed: int | None = typer.Option(None, "--seed", help="Override the RNG seed."),
) -> None:
    """Run a lab and write outputs (CSV/JSON) + a matplotlib figure to DIR."""
    overrides = _parse_params(param)
    try:
        lab = load_lab(lab_id)
        outputs = run_lab(lab, overrides, seed=seed)
        merged_inputs = lab.manifest.coerce_inputs(overrides)
        out_dir = out / lab.manifest.id
        written = write_outputs(out_dir, lab, merged_inputs, outputs)
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    table = Table(title=f"runlab run {lab.manifest.id}")
    table.add_column("artifact", style="cyan")
    table.add_column("path")
    for name, path in written.items():
        table.add_row(name, str(path))
    console.print(table)


def _print_report(report) -> None:
    color = {"PASS": "green", "FAIL": "red", "ERROR": "red"}[report.status()]
    head = f"[{color}]{report.status()}[/{color}] {report.lab_id}  ({report.metric}, tol={report.tolerance:g})"
    body = report.error if report.error else report.detail
    console.print(head)
    if body:
        console.print(f"   {body}")


@app.command()
def validate(
    lab_id: str | None = typer.Argument(None, help="Lab id (omit with --all)."),
    all_labs: bool = typer.Option(
        False, "--all", help="Validate every lab; nonzero exit on any failure."
    ),
    seed: int | None = typer.Option(None, "--seed", help="Override the RNG seed."),
) -> None:
    """Run a lab and compare to golden/ using the manifest metric + tolerance."""
    if all_labs:
        labs = discover_labs()
        if not labs:
            err_console.print("[yellow]No labs found.[/yellow]")
            raise typer.Exit(code=1)
        any_fail = False
        for lid in sorted(labs):
            info = labs[lid]
            if not info.ok:
                err_console.print(f"[red]ERROR[/red] {lid}: {info.error}")
                any_fail = True
                continue
            try:
                report = validate_lab(load_lab(lid))
            except Exception as exc:  # noqa: BLE001
                err_console.print(f"[red]ERROR[/red] {lid}: {exc}")
                any_fail = True
                continue
            _print_report(report)
            any_fail = any_fail or not report.passed
        raise typer.Exit(code=1 if any_fail else 0)

    if not lab_id:
        raise typer.BadParameter("provide a lab id or use --all")
    try:
        report = validate_lab(load_lab(lab_id))
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    _print_report(report)
    raise typer.Exit(code=0 if report.passed else 1)


@app.command()
def env(
    lab_id: str = typer.Argument(..., help="Lab id or path."),
    build_docker: bool = typer.Option(
        False, "--build-docker", help="Build the lab's Docker image."
    ),
) -> None:
    """Print a lab's pinned environment, or build its Docker image."""
    try:
        lab = load_lab(lab_id)
    except Exception as exc:  # noqa: BLE001
        err_console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    e = lab.manifest.environment
    conda_lock = (lab.lab_dir / e.conda_lock) if e.conda_lock else None
    dockerfile = (lab.lab_dir / e.dockerfile) if e.dockerfile else None

    console.print(
        Panel.fit(
            f"conda_lock : {conda_lock or '-'}\n" f"dockerfile : {dockerfile or '-'}",
            title=f"environment for {lab.manifest.id}",
            border_style="cyan",
        )
    )
    if conda_lock and conda_lock.exists():
        console.rule(str(conda_lock))
        console.print(conda_lock.read_text(encoding="utf-8"))

    if build_docker:
        if not dockerfile or not dockerfile.exists():
            err_console.print("[red]error:[/red] no Dockerfile declared/found for this lab")
            raise typer.Exit(code=1)
        # Build context is the repo root (Dockerfiles install runlab from source).
        context = lab.lab_dir
        for parent in [lab.lab_dir, *lab.lab_dir.parents]:
            if (parent / "pyproject.toml").exists():
                context = parent
                break
        tag = f"runlab-{lab.manifest.id}:latest"
        console.print(f"[cyan]Building[/cyan] {tag} from {dockerfile} (context {context}) ...")
        proc = subprocess.run(
            ["docker", "build", "-f", str(dockerfile), "-t", tag, str(context)],
        )
        raise typer.Exit(code=proc.returncode)


@app.command()
def serve() -> None:
    """Start the RunLab MCP server (stdio transport)."""
    try:
        from runlab.mcp_server import main as serve_main
    except ModuleNotFoundError as exc:
        err_console.print(
            f"[red]error:[/red] MCP SDK not installed ({exc}). Install with: pip install 'runlab[mcp]'"
        )
        raise typer.Exit(code=1) from exc
    serve_main()


def main() -> None:  # console-script entrypoint
    app()


if __name__ == "__main__":
    sys.exit(app())

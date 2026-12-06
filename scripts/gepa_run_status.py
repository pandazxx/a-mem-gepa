#!/usr/bin/env python
"""Where is a GEPA run's time going? Reads results/<label>/ (live or
finished) and prints builds vs metric calls, iterations vs acceptances, and
the worst-case remaining cost. See src/amem_gepa/run_status.py."""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer()


@app.command()
def main(
    run_dir: str = typer.Argument(..., help="results/<run label> (the directory with adapter_stats.json)"),
    budget: int = typer.Option(None, "--budget", help="max_metric_calls of the run; default read from configs/base.yaml by stage type"),
    config: str = typer.Option("configs/base.yaml", "--config"),
    iterations: bool = typer.Option(False, "--iterations", help="Also print the per-iteration table from run_log.json"),
    as_json: bool = typer.Option(False, "--json"),
):
    from amem_gepa.run_status import collect, format_iterations, format_report

    path = Path(run_dir)
    if budget is None:
        try:
            import yaml

            cfg = yaml.safe_load(Path(config).read_text())
            stage = json.loads((path / "stage.json").read_text()) if (path / "stage.json").exists() else {}
            section = cfg.get("gepa_single_component", {}) if stage.get("component") else {}
            budget = int(section.get("max_metric_calls") or cfg["gepa"]["max_metric_calls"])
        except Exception:  # noqa: BLE001 -- budget is only used for the worst-case line
            budget = None
    report = collect(path, budget=budget)
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(format_report(report))
    if iterations:
        log = path / "run_log.json"
        if log.exists():
            typer.echo("\n" + format_iterations(json.loads(log.read_text())))


if __name__ == "__main__":
    app()

#!/usr/bin/env python
"""LLM format-failure statistics for a GEPA run: how often the task model's
replies were unusable (per prompt kind, from the cached build traces) and
how often the coach's rewritten template failed validation. See
src/amem_gepa/failure_stats.py."""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer()


@app.command()
def main(
    run_dir: str = typer.Argument(..., help="results/<run label>"),
    cache_dir: str = typer.Option("results/gepa_cache", "--cache-dir"),
    as_json: bool = typer.Option(False, "--json"),
):
    from amem_gepa.failure_stats import coach_stats, format_report, task_model_stats

    task = task_model_stats(Path(run_dir), Path(cache_dir))
    coach = coach_stats(Path(run_dir))
    if as_json:
        typer.echo(json.dumps({"task_model": task, "coach": coach}, indent=2))
    else:
        typer.echo(format_report(task, coach))


if __name__ == "__main__":
    app()

#!/usr/bin/env python
"""Move a pre-model-keyed GEPA build cache (results/gepa_cache/<hash>/...) into
the backend/model-keyed layout (results/gepa_cache/<backend>_<model>/<hash>/...).

The cache used to be keyed by candidate prompts + conversation only, so a
model switch would have silently reused another model's memories. You assert
here which backend/model built the legacy entries; every build dir gets a
build_meta.json recording it. Prints the plan without --yes.
"""

from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer()


@app.command()
def main(
    backend: str = typer.Argument(..., help="Backend the legacy entries were built with, e.g. ollama"),
    model: str = typer.Argument(..., help="Model the legacy entries were built with, e.g. qwen3.5:9b"),
    cache_dir: str = typer.Option("results/gepa_cache", "--cache-dir"),
    yes: bool = typer.Option(False, "--yes", help="Actually move (otherwise: print the plan)."),
):
    from amem_gepa.gepa_adapter import (
        build_cache_signature,
        legacy_cache_entries,
        migrate_legacy_cache,
    )

    cache = Path(cache_dir)
    legacy = legacy_cache_entries(cache)
    target = cache / build_cache_signature(backend, model)
    if not legacy:
        typer.echo(f"No legacy entries under {cache}; nothing to do.")
        raise typer.Exit(code=0)
    typer.echo(f"{len(legacy)} legacy candidate-hash dirs under {cache} -> {target}/")
    for p in legacy:
        builds = sorted(d.name for d in p.iterdir() if d.is_dir())
        typer.echo(f"  {p.name}: {len(builds)} builds ({', '.join(builds[:4])}{', ...' if len(builds) > 4 else ''})")
    if not yes:
        typer.echo("\nDry run. Rerun with --yes to move them. Only do this if they were built with "
                   f"{backend}/{model}; a wrong assertion poisons every later run.")
        raise typer.Exit(code=0)
    moved = migrate_legacy_cache(cache, backend, model)
    typer.echo(f"Moved {len(moved)} candidate dirs; build_meta.json written in each build dir.")


if __name__ == "__main__":
    app()

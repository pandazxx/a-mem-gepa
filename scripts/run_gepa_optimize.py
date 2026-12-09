#!/usr/bin/env python
"""Run a GEPA optimization over the paper-repro pipeline's four memory
prompts (docs/decisions/0014, 0015) -- all four round-robin by default, or
ONE of them with the other three frozen at the seed when --component is
given (docs/decisions/0019: one stage per prompt, note_construction first,
each stage seeded from the previous stage's winner via --seed-file).

Costs real API money and wall-clock (each memory build is a full
conversation replay -- ~45 min / ~$0.35 on GPT-4o-mini per
docs/experiments/002's calibration). Per CLAUDE.md's "Cost awareness", this
script REFUSES to start without --yes: run it once without --yes to see the
plan (models, budget, estimated builds), confirm with whoever pays, then
rerun with --yes.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import typer
from dotenv import load_dotenv

app = typer.Typer()


def _val_manifest_entry(inst) -> dict:
    return {"conversation_id": inst.conversation_id, "question": inst.question, "category": inst.category}


@app.command()
def main(
    config: str = typer.Option(..., "--config"),
    yes: bool = typer.Option(False, "--yes", help="Actually start the run (otherwise: print the plan and exit)."),
    run_label: str = typer.Option(
        None,
        "--run-label",
        help="Results dir name; default: gepa_<timestamp>. Reuse a label to RESUME an interrupted "
        "run: GEPA state is reloaded from results/<label>/gepa_state.bin, finished builds come "
        "from the build cache, and an in-progress build resumes from its last turn checkpoint "
        "(docs/decisions/0017).",
    ),
    smoke: bool = typer.Option(
        False,
        "--smoke",
        help="Tiny sanity run on truncated conversations (gepa_smoke config section): validates the "
        "build -> cache -> QA -> reflection -> acceptance loop end to end. Plumbing only -- its "
        "numbers mean nothing (docs/decisions/0015).",
    ),
    component: str = typer.Option(
        None,
        "--component",
        help="Optimize ONLY this prompt (note_construction, evolution_decision, evolution_strengthen, "
        "evolution_update_neighbors); the other three are frozen byte-for-byte at the seed "
        "(docs/decisions/0019). Applies the gepa_single_component config overrides.",
    ),
    seed_candidate_dir: str = typer.Option(
        None,
        "--seed-candidate-dir",
        help="Directory with the 4 seed prompt files; default: gepa.seed_candidate_dir "
        "(the paper's prompts). E.g. a previous stage's results/<label>/best_candidate/.",
    ),
    seed_file: list[str] | None = typer.Option(  # noqa: B008 -- typer idiom, as the options above
        None,
        "--seed-file",
        help="component=path: replace one seed component with that file (repeatable). How a stage "
        "starts from the previous stage's committed winner, e.g. "
        "--seed-file note_construction=src/amem_gepa/prompts/note_construction.v1.txt",
    ),
    max_metric_calls: int = typer.Option(
        None, "--max-metric-calls", help="Override the config's metric-call budget for this run."
    ),
    proxy: str = typer.Option(
        None,
        "--proxy",
        help="note_construction stages only (docs/decisions/0020): 'evidence' or 'competitors' scores "
        "candidates on the SEED-built memory with only the question-relevant notes re-constructed, "
        "instead of a full build per candidate (~4-20 min vs ~90 min per rollout). A training-time "
        "surrogate: re-score the winner with a full build (`just gepa-test-eval <best> --split val`) "
        "before committing it. Default: gepa_single_component.proxy_mode (none).",
    ),
    qa_temperature: float = typer.Option(
        None,
        "--qa-temperature",
        help="Temperature for QA-time calls (keyword query + answer) in every training/validation rollout "
        "(docs/decisions/0022). Default: gepa.qa_temperature (0.0 = deterministic answering, so GEPA "
        "selects on memory quality rather than answer-sampling noise). Builds are never affected. "
        "Pass -1 to use the paper's temperatures.",
    ),
    minibatch: int = typer.Option(
        None, "--minibatch", help="Override reflection_minibatch_size (groups = builds per iteration)."
    ),
    acceptance: str = typer.Option(
        None,
        "--acceptance",
        help="'all' (default for --component stages, docs/decisions/0022): a child must beat its parent on "
        "EVERY minibatch group; 'sum': gepa's default, sum of scores.",
    ),
    max_hours: float = typer.Option(
        None,
        "--max-hours",
        help="Stop (gracefully, at an iteration boundary) after this much wall-clock, whichever of this "
        "and max_metric_calls comes first. The metric-call budget is the wrong unit for full-build "
        "stages: with a strict acceptance rule nearly every call is a child build (~1 h each).",
    ),
    max_iterations: int = typer.Option(
        None, "--max-iterations", help="Stop after this many GEPA iterations (resumes count from the saved state)."
    ),
    rescore_top_k: int = typer.Option(
        None,
        "--rescore-top-k",
        help="After the run, re-evaluate the seed and the top-k candidates fresh on validation and report "
        "those next to GEPA's (docs/decisions/0022, winner's curse). Default: gepa.rescore_top_k (3); 0 disables.",
    ),
):
    load_dotenv()

    from amem_gepa.config import load_config
    from amem_gepa.datasets.locomo import (
        build_question_groups,
        build_val_subset,
        load_split,
        truncate_instances,
    )
    from amem_gepa.gepa_adapter import AMemGEPAAdapter
    from amem_gepa.gepa_stages import (
        COMPONENT_ORDER,
        FixedComponentSelector,
        MaxIterationsStopper,
        changed_components,
        format_rescore,
        frozen_components,
        load_seed_candidate,
        make_acceptance,
        parse_seed_override,
        rescore_candidates,
        worst_case_builds,
    )
    from amem_gepa.reflection_lm import ReflectionSettings, build_reflection_lm, reflection_stats
    from amem_gepa.repro_injection import (
        COMPONENTS,
        candidate_hash,
        load_baseline_candidate,
        validate_candidate,
    )

    cfg = load_config(config)
    gepa_cfg = dict(cfg["gepa"])
    if component:
        if component not in COMPONENTS:
            typer.echo(f"ERROR: --component must be one of {', '.join(COMPONENTS)}, got {component!r}")
            raise typer.Exit(code=1)
        # Single-component stages get their own budget (docs/decisions/0019);
        # smoke overrides still win below so `just gepa-smoke --component x`
        # stays a tiny plumbing check.
        gepa_cfg.update(cfg.get("gepa_single_component", {}))
    if smoke:
        gepa_cfg.update(cfg.get("gepa_smoke", {}))
    if max_metric_calls is not None:
        gepa_cfg["max_metric_calls"] = max_metric_calls
    if minibatch is not None:
        gepa_cfg["reflection_minibatch_size"] = minibatch
    if qa_temperature is not None:
        gepa_cfg["qa_temperature"] = None if qa_temperature < 0 else qa_temperature
    qa_temp = gepa_cfg.get("qa_temperature", None)
    acceptance_name = acceptance or gepa_cfg.get("acceptance", "all" if component else "sum")
    top_k = rescore_top_k if rescore_top_k is not None else int(gepa_cfg.get("rescore_top_k", 3))
    proxy_mode = proxy or gepa_cfg.get("proxy_mode", "none") or "none"
    if proxy_mode != "none":
        if proxy_mode not in ("evidence", "competitors"):
            typer.echo(f"ERROR: --proxy must be 'evidence' or 'competitors', got {proxy_mode!r}")
            raise typer.Exit(code=1)
        if component != "note_construction":
            typer.echo("ERROR: --proxy is only valid with --component note_construction (docs/decisions/0020)")
            raise typer.Exit(code=1)
    backend = cfg["models"]["paper_repro_backend"]
    model = cfg["models"]["paper_repro_model"]
    reflection_lm = cfg["models"]["gepa_reflection_lm"]
    reflection = ReflectionSettings.from_config(reflection_lm, gepa_cfg.get("reflection"))
    # One knob for the task model's Ollama thinking mode, shared with `just
    # reproduce` and `just gepa-test-eval` (docs/decisions/0021).
    task_think = bool(cfg.get("paper_repro", {}).get("thinking", False))

    seed_dir = Path(seed_candidate_dir or gepa_cfg["seed_candidate_dir"])
    try:
        seed_overrides = dict(parse_seed_override(spec) for spec in (seed_file or []))
        seed_candidate = load_seed_candidate(seed_dir, seed_overrides)
    except (ValueError, OSError) as e:
        typer.echo(f"ERROR: could not assemble the seed candidate: {e}")
        raise typer.Exit(code=1)
    problems = validate_candidate(seed_candidate)
    if problems:
        typer.echo(f"Seed candidate invalid: {problems}")
        raise typer.Exit(code=1)
    baseline_candidate = load_baseline_candidate(Path(cfg["gepa"]["seed_candidate_dir"]))
    seed_differs_from_paper = changed_components(seed_candidate, baseline_candidate)
    frozen = frozen_components(seed_candidate, component) if component else {}

    train_instances = load_split("train")
    val_instances = load_split("val")
    if smoke:
        max_turns = gepa_cfg.get("max_turns", 40)
        train_instances = truncate_instances(train_instances, max_turns)
        val_instances = truncate_instances(val_instances, max_turns)
        keep = gepa_cfg.get("train_conversations", 2)
        kept_ids = sorted({i.conversation_id for i in train_instances})[:keep]
        train_instances = [i for i in train_instances if i.conversation_id in kept_ids]

    trainset = build_question_groups(
        train_instances, per_category=gepa_cfg["train_questions_per_category"]
    )
    valset = build_val_subset(
        val_instances,
        per_category_per_conversation=gepa_cfg["val_questions_per_category_per_conversation"],
    )
    if not trainset or not valset:
        typer.echo("ERROR: empty trainset or valset (smoke truncation too aggressive?)")
        raise typer.Exit(code=1)

    # The val subset is derived deterministically, but commit it as a
    # manifest anyway (same reasoning as configs/locomo_split.json): if the
    # dataset file ever changes upstream, the subset should change via a
    # reviewed diff, not silently. Smoke runs skip this entirely -- their
    # truncated subset is not the real one and must not touch the manifest.
    if not smoke:
        manifest_path = Path(gepa_cfg.get("val_subset_manifest", "configs/gepa_val_subset.json"))
        manifest = [_val_manifest_entry(inst) for inst in valset]
        if manifest_path.exists():
            committed = json.loads(manifest_path.read_text())
            if committed != manifest:
                typer.echo(
                    f"ERROR: derived val subset differs from committed {manifest_path} "
                    "(dataset drift or a parameter change). Regenerate the manifest deliberately "
                    "(delete it and rerun) and review the diff before optimizing."
                )
                raise typer.Exit(code=1)
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            typer.echo(f"Wrote val-subset manifest to {manifest_path} -- commit it with this run's PR.")

    default_label = (
        f"gepa_{'smoke_' if smoke else ''}{component + '_' if component else ''}"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    label = run_label or default_label
    run_dir = Path("results") / label

    train_convs = sorted({g.conversation_id for g in trainset})
    val_convs = sorted({i.conversation_id for i in valset})
    minibatch = gepa_cfg.get("reflection_minibatch_size", 2)

    typer.echo(f"GEPA run plan{' (SMOKE -- plumbing check, numbers are meaningless)' if smoke else ''}")
    typer.echo(f"  task backend/model:   {backend} / {model}")
    if backend == "ollama":
        typer.echo(
            f"  task thinking:        {'ON' if task_think else 'off'} (paper_repro.thinking, "
            f"docs/decisions/0016/0021{'; separate build cache' if task_think else ''})"
        )
    if smoke:
        typer.echo(f"  smoke truncation:     first {gepa_cfg.get('max_turns', 40)} turns per conversation")
    typer.echo(f"  reflection (coach):   {reflection.describe()}")
    if component:
        typer.echo(f"  optimizing:           {component} ONLY (docs/decisions/0019)")
        typer.echo(f"  frozen at the seed:   {', '.join(frozen)}")
        stage_idx = COMPONENT_ORDER.index(component)
        typer.echo(
            f"  stage:                {stage_idx + 1}/{len(COMPONENT_ORDER)} in the suggested order "
            f"{' -> '.join(COMPONENT_ORDER)}"
        )
    else:
        typer.echo(f"  components:           {', '.join(COMPONENTS)} (round-robin, all four mutable)")
    if backend == "ollama":
        ctx = cfg.get("paper_repro", {}).get("num_ctx")
        typer.echo(
            "  task context window:  "
            + (f"num_ctx={ctx}" if ctx else "Ollama server default (often 4096 -- k=10 QA prompts and neighbour "
               "prompts exceed that and are truncated silently; set paper_repro.num_ctx)")
        )
    if proxy_mode != "none":
        typer.echo(
            f"  evaluation:           PROXY '{proxy_mode}' (docs/decisions/0020) -- seed-built memory, only "
            f"evidence{' + top-' + str(gepa_cfg.get('proxy_competitors_k', 10)) + ' competitor' if proxy_mode == 'competitors' else ''} "
            "notes re-constructed per candidate. Validation/minibatch numbers are SURROGATE scores; "
            "re-score the winner with a full build before committing it."
        )
    else:
        typer.echo("  evaluation:           full memory build per candidate")
    typer.echo(f"  seed candidate:       {seed_dir}")
    for name, path in sorted(seed_overrides.items()):
        typer.echo(f"    override:           {name} <- {path}")
    typer.echo(
        "  seed vs paper:        "
        + (
            f"differs on {', '.join(seed_differs_from_paper)} (a later stage)"
            if seed_differs_from_paper
            else "identical to the paper's prompts"
        )
    )
    typer.echo(f"  trainset:             {len(trainset)} groups over {len(train_convs)} conversations")
    typer.echo(f"  valset:               {len(valset)} questions over {len(val_convs)} conversations")
    typer.echo(f"  reflection minibatch: {minibatch} groups (= up to {minibatch} memory builds/iteration)")
    typer.echo(f"  acceptance:           {acceptance_name} ({'child must beat parent on every group' if acceptance_name == 'all' else 'sum of group scores'})")
    typer.echo(
        "  QA temperature:       "
        + (f"{qa_temp} for training/validation rollouts (docs/decisions/0022; builds unaffected)" if qa_temp is not None else "paper's (0.7 / temperature_c5)")
    )
    typer.echo(f"  run-end re-score:     seed + top-{top_k} candidates, fresh on validation" if top_k else "  run-end re-score:     off")
    typer.echo(f"  max_metric_calls:     {gepa_cfg['max_metric_calls']}")
    typer.echo(
        f"  budget arithmetic:    each full val eval costs {len(valset)} metric calls "
        f"(+{len(val_convs)} builds, cached per candidate); each minibatch costs {minibatch}."
    )
    if proxy_mode == "none":
        worst = worst_case_builds(gepa_cfg["max_metric_calls"], len(valset), minibatch)
        typer.echo(
            f"  WORST CASE:           if nothing is accepted, the budget buys ~{worst // minibatch} iterations "
            f"= ~{worst} child builds (~{worst} h at ~1 h/build on a local 9B model). Cap with --max-hours "
            f"/ --max-iterations{'' if (max_hours or max_iterations) else ' -- neither is set'}."
        )
    if max_hours:
        typer.echo(f"  wall-clock cap:       {max_hours} h (graceful stop at the next iteration boundary)")
    if max_iterations:
        typer.echo(f"  iteration cap:        {max_iterations} iterations")
    typer.echo(f"  adversarial scoring:  {gepa_cfg.get('adversarial_scoring', 'refusal')} (docs/decisions/0015)")
    resuming = (run_dir / "gepa_state.bin").exists()
    resume_note = "  (RESUMING -- gepa_state.bin found)" if resuming else ""
    typer.echo(f"  run dir:              {run_dir}{resume_note}")
    typer.echo(
        f"  build checkpoints:    every {gepa_cfg.get('build_checkpoint_every_turns', 20)} turns; "
        f"progress lines every {gepa_cfg.get('progress_log_every', 10)} turns/questions"
    )
    typer.echo(
        f"  interrupt/resume:     Ctrl-C (or `touch {run_dir}/gepa.stop` for a graceful stop), "
        f"then rerun with --run-label {label}"
    )

    if not yes:
        typer.echo("\nDry plan only. Confirm budget/models per CLAUDE.md, then rerun with --yes.")
        raise typer.Exit(code=0)

    # A resumed run must be the same stage: GEPA's state file carries the
    # candidate pool but not which component was being optimized or which
    # seed it grew from. Resuming under a different --component would freeze
    # the wrong three prompts and zero-score the pool's own candidates.
    stage_path = run_dir / "stage.json"
    # qa_temperature is part of the run's identity: GEPA's state carries
    # scores produced at one temperature, and resuming under another would
    # mix two scales (docs/decisions/0022).
    stage_info = {
        "component": component,
        "seed_hash": candidate_hash(seed_candidate),
        "proxy_mode": proxy_mode,
        "qa_temperature": qa_temp,
    }
    if stage_path.exists():
        prior = json.loads(stage_path.read_text())
        if prior != stage_info:
            typer.echo(
                f"ERROR: {run_dir} was started as {prior} but this invocation is {stage_info}. "
                "Resume with the same --component and seed, or pick a new --run-label."
            )
            raise typer.Exit(code=1)

    # Preflight: one tiny completion through the exact controller stack the
    # run will use, so a wrong OLLAMA_HOST / missing model fails in seconds
    # with a clear error instead of an hour into the first build. (Two
    # same-purpose env vars exist -- OLLAMA_HOST for this native-ollama
    # path, OLLAMA_API_BASE for the LiteLLM-routed pipelines; see
    # docs/decisions/0013's dual-variable warning.)
    from amem_gepa.paper_repro import ensure_repro_repo_importable

    ensure_repro_repo_importable()
    from memory_layer_robust import RobustLLMController

    typer.echo(f"Preflight: pinging {backend}/{model} ...")
    RobustLLMController(backend=backend, model=model, check_connection=True)
    typer.echo("Preflight OK.")

    import gepa

    # Progress/ETA lines from the adapter (docs/decisions/0017) go to the
    # console AND results/<label>/amem_gepa.log, so a run started in the
    # background (CLAUDE.md's preference for long jobs) can be followed
    # with `tail -f`. GEPA's own engine log is run_log.txt in the same dir.
    run_dir.mkdir(parents=True, exist_ok=True)
    stage_path.write_text(json.dumps(stage_info, indent=2) + "\n")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "amem_gepa.log")],
    )
    if resuming:
        logging.getLogger("amem_gepa.run_gepa_optimize").info("resuming GEPA run from %s", run_dir)

    adapter = AMemGEPAAdapter(
        backend=backend,
        model=model,
        retrieve_k=gepa_cfg.get("retrieve_k", 10),
        temperature_c5=gepa_cfg.get("temperature_c5", 0.5),
        cache_dir=Path(gepa_cfg.get("cache_dir", "results/gepa_cache")),
        adversarial_scoring=gepa_cfg.get("adversarial_scoring", "refusal"),
        checkpoint_every_turns=gepa_cfg.get("build_checkpoint_every_turns", 20),
        log_every=gepa_cfg.get("progress_log_every", 10),
        max_metric_calls=gepa_cfg["max_metric_calls"],
        stats_path=run_dir / "adapter_stats.json",
        frozen_components=frozen,
        task_think=task_think,
        task_num_ctx=cfg.get("paper_repro", {}).get("num_ctx"),
        seed_candidate=seed_candidate,
        proxy_mode=proxy_mode,
        proxy_competitors_k=gepa_cfg.get("proxy_competitors_k", 10),
        qa_temperature=qa_temp,
    )
    coach = build_reflection_lm(reflection)

    # Provenance for chaining stages and for the experiment doc's prompt
    # diff: the exact seed this run started from, next to its winner.
    seed_out = run_dir / "seed_candidate"
    seed_out.mkdir(parents=True, exist_ok=True)
    for name, text in seed_candidate.items():
        (seed_out / f"{name}.txt").write_text(text)

    stoppers = []
    if max_hours:
        from gepa.utils.stop_condition import TimeoutStopCondition

        stoppers.append(TimeoutStopCondition(timeout_seconds=max_hours * 3600))
    if max_iterations:
        stoppers.append(MaxIterationsStopper(max_iterations))

    result = gepa.optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=coach,
        reflection_minibatch_size=minibatch,
        max_metric_calls=gepa_cfg["max_metric_calls"],
        # Coach spend cap (docs/decisions/0021); None = no cap. Ollama
        # reports $0 so the cap is inert there.
        max_reflection_cost=reflection.max_cost_usd,
        # One component per stage (docs/decisions/0019) or GEPA's default
        # round-robin over all four.
        module_selector=FixedComponentSelector(component) if component else "round_robin",
        # docs/decisions/0022: 'all' = a child must beat its parent on every
        # minibatch group; gepa's default 'sum' let one lucky group carry it.
        acceptance_criterion=make_acceptance(acceptance_name),
        # Wall-clock / iteration caps (docs/decisions/0022 addendum); gepa
        # also adds its own FileStopper (results/<label>/gepa.stop) and the
        # metric-call stopper, any of which ends the run.
        stop_callbacks=stoppers or None,
        run_dir=str(run_dir),
        display_progress_bar=True,
        raise_on_exception=False,
    )

    best_dir = run_dir / "best_candidate"
    best_dir.mkdir(parents=True, exist_ok=True)
    for name, text in result.best_candidate.items():
        (best_dir / f"{name}.txt").write_text(text)

    # docs/decisions/0022: GEPA's best score is a max over noisy draws. Give the
    # seed and the top candidates one fresh, unbiased evaluation each and
    # report those side by side; the fresh seed is the fair baseline.
    rescore_rows: list[dict] = []
    if top_k:
        typer.echo(f"\nRun-end re-score: seed + top-{top_k} candidates on the {len(valset)}-question validation set ...")
        rescore_rows = rescore_candidates(
            adapter, list(result.candidates), list(result.val_aggregate_scores), valset, top_k=top_k
        )
        (run_dir / "rescore.json").write_text(json.dumps(rescore_rows, indent=2))
        typer.echo(format_rescore(rescore_rows))
        best_fresh = rescore_rows[0]
        if best_fresh["idx"] != result.best_idx:
            typer.echo(
                f"NOTE: fresh re-score ranks candidate {best_fresh['idx']} first, not GEPA's best "
                f"({result.best_idx}). best_candidate/ is GEPA's; best_fresh_candidate/ is the fresh winner."
            )
        fresh_dir = run_dir / "best_fresh_candidate"
        fresh_dir.mkdir(parents=True, exist_ok=True)
        for name, text in result.candidates[best_fresh["idx"]].items():
            (fresh_dir / f"{name}.txt").write_text(text)

    best_changed = changed_components(result.best_candidate, seed_candidate)
    frozen_intact = all(result.best_candidate.get(n) == t for n, t in frozen.items())
    if component and not frozen_intact:
        # Cannot happen with FixedComponentSelector + the adapter guard; if it
        # ever does, the stage's result is not a single-prompt result.
        typer.echo(f"ERROR: a frozen component changed in the best candidate: {best_changed}")

    summary = {
        "smoke": smoke,
        "resumed": resuming,
        "component": component,
        "proxy_mode": proxy_mode,
        "qa_temperature": qa_temp,
        "acceptance": acceptance_name,
        "reflection_minibatch_size": minibatch,
        "max_hours": max_hours,
        "max_iterations": max_iterations,
        "rescore": rescore_rows,
        "frozen_components": sorted(frozen),
        "frozen_intact": frozen_intact,
        "seed_candidate_dir": str(seed_dir),
        "seed_overrides": {k: str(v) for k, v in sorted(seed_overrides.items())},
        "seed_differs_from_paper_on": seed_differs_from_paper,
        "best_changed_components": best_changed,
        "best_val_aggregate": result.val_aggregate_scores[result.best_idx],
        "num_candidates": len(result.candidates),
        # Whole-run totals, carried across interruptions via adapter_stats.json.
        **adapter.stats(),
        "config": config,
        "backend": backend,
        "model": model,
        "task_thinking": task_think,
        "reflection_lm": reflection_lm,
        "reflection": reflection.to_dict(),
        **reflection_stats(coach),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(
        f"\nBest candidate saved under {best_dir}/. To adopt it, copy each file to "
        "src/amem_gepa/prompts/<component>.v<N>.txt (never overwrite baseline_repro/, per CLAUDE.md) "
        "and write the docs/experiments/NNN-*.md entry, including Cost, in the same PR."
    )
    if proxy_mode != "none":
        typer.echo(
            f"\nPROXY RUN (docs/decisions/0020): best_val_aggregate above is a surrogate score. Before "
            f"committing this winner, re-score it with full builds on validation:\n"
            f"  just gepa-test-eval {best_dir} --split val --yes"
        )
    if component:
        nxt = COMPONENT_ORDER.index(component) + 1
        if nxt < len(COMPONENT_ORDER):
            typer.echo(
                f"Next stage (docs/decisions/0019), after the held-out check decides whether to keep "
                f"this winner:\n  just gepa-optimize-component {COMPONENT_ORDER[nxt]} "
                f"--seed-file {component}=src/amem_gepa/prompts/{component}.v<N>.txt --yes"
            )


if __name__ == "__main__":
    app()

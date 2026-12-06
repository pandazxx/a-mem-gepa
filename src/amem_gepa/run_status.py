"""Read a GEPA run directory (finished or in progress) and explain where its
time is going: builds vs metric calls, iterations vs acceptances, and the
worst-case remaining cost. Pure file reading; safe on a live run.

Files consumed (all optional; the report says what was missing):
    adapter_stats.json  -- builds, cache hits, LLM calls, QA, elapsed (per evaluate())
    run_log.json        -- one entry per GEPA iteration; accepted ones carry new_program_idx
    stage.json          -- component / seed hash / proxy mode / qa_temperature
    amem_gepa.log       -- last run-level progress line, for the human-readable tail
    summary.json        -- present only when the run finished
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d:
        return f"{d}d{h}h{m}m"
    if h:
        return f"{h}h{m}m"
    return f"{m}m"


def collect(run_dir: Path, budget: int | None = None, minibatch: int | None = None) -> dict:
    stats = _load_json(run_dir / "adapter_stats.json") or {}
    run_log = _load_json(run_dir / "run_log.json") or []
    stage = _load_json(run_dir / "stage.json") or {}
    summary = _load_json(run_dir / "summary.json")

    iterations = len(run_log)
    accepted = [e for e in run_log if e.get("new_program_idx") is not None]
    # minibatch size: from the first entry's subsample ids unless given
    if minibatch is None and run_log:
        ids = run_log[0].get("subsample_ids") or (run_log[0].get("tasks") or [{}])[0].get("subsample_ids") or []
        minibatch = len(ids) or None

    builds = int(stats.get("builds_performed", 0))
    hits = int(stats.get("build_cache_hits", 0))
    build_s = float(stats.get("build_seconds", 0.0))
    avg_build = build_s / builds if builds else None
    metric_calls = int(stats.get("metric_calls", 0))
    elapsed = float(stats.get("elapsed_seconds", 0.0)) or None
    proxy = stage.get("proxy_mode", "none") if stage else (summary or {}).get("proxy_mode", "none")

    remaining_calls = (budget - metric_calls) if budget else None
    # Worst case: no further acceptance -> every remaining call is a child build
    # (full-build stage) or a proxy evaluation (proxy stage).
    worst_builds = remaining_calls if (remaining_calls and proxy == "none") else 0
    worst_time = worst_builds * avg_build if (worst_builds and avg_build) else None

    last_line = None
    log = run_dir / "amem_gepa.log"
    if log.exists():
        for line in reversed(log.read_text().splitlines()[-500:]):
            if "run: builds=" in line:
                last_line = re.sub(r"^\S+ \S+ INFO ", "", line)
                break

    return {
        "run_dir": str(run_dir),
        "finished": summary is not None,
        "component": stage.get("component"),
        "proxy_mode": proxy,
        "qa_temperature": stage.get("qa_temperature"),
        "elapsed_seconds": elapsed,
        "builds_performed": builds,
        "build_cache_hits": hits,
        "builds_resumed": int(stats.get("builds_resumed", 0)),
        "avg_build_seconds": avg_build,
        "build_share": (build_s / elapsed) if (elapsed and build_s) else None,
        "proxy_evaluations": int(stats.get("proxy_evaluations", 0)),
        "questions_answered": int(stats.get("questions_answered", 0)),
        "llm_calls": int(stats.get("llm_calls", 0)),
        "metric_calls": metric_calls,
        "budget": budget,
        "iterations": iterations,
        "accepted": len(accepted),
        "accepted_iterations": [e.get("i") for e in accepted],
        "minibatch": minibatch,
        "remaining_calls": remaining_calls,
        "worst_case_remaining_builds": worst_builds,
        "worst_case_remaining_seconds": worst_time,
        "last_progress_line": last_line,
        "missing": [
            name
            for name, present in (
                ("adapter_stats.json", bool(stats)),
                ("run_log.json", bool(run_log)),
                ("stage.json", bool(stage)),
            )
            if not present
        ],
    }


def format_report(r: dict) -> str:
    lines = [f"GEPA run: {r['run_dir']}  ({'finished' if r['finished'] else 'IN PROGRESS'})"]
    if r["component"]:
        lines.append(
            f"  stage:            {r['component']}  proxy={r['proxy_mode']}  qa_temperature={r['qa_temperature']}"
        )
    lines.append(f"  elapsed:          {_fmt_duration(r['elapsed_seconds'])}")
    share = f" ({r['build_share'] * 100:.0f}% of elapsed)" if r["build_share"] is not None else ""
    lines.append(
        f"  builds:           {r['builds_performed']} performed, {r['build_cache_hits']} cache hits, "
        f"avg {_fmt_duration(r['avg_build_seconds'])} per build{share}"
    )
    if r["proxy_evaluations"]:
        lines.append(f"  proxy evals:      {r['proxy_evaluations']}")
    lines.append(f"  questions:        {r['questions_answered']} answered, {r['llm_calls']} LLM calls")
    budget = f" / {r['budget']}" if r["budget"] else ""
    lines.append(f"  metric calls:     {r['metric_calls']}{budget}")
    rate = f" ({r['accepted'] / r['iterations'] * 100:.0f}%)" if r["iterations"] else ""
    lines.append(
        f"  iterations:       {r['iterations']} ({r['minibatch'] or '?'} groups each), "
        f"{r['accepted']} accepted{rate}"
        + (f" at iterations {r['accepted_iterations']}" if r["accepted"] else "")
    )
    if r["remaining_calls"] is not None:
        if r["proxy_mode"] == "none":
            lines.append(
                f"  worst case left:  {r['remaining_calls']} metric calls = up to "
                f"{r['worst_case_remaining_builds']} child builds"
                + (f" = ~{_fmt_duration(r['worst_case_remaining_seconds'])} at the current build rate"
                   if r["worst_case_remaining_seconds"] else "")
                + " if nothing more is accepted"
            )
        else:
            lines.append(f"  remaining:        {r['remaining_calls']} metric calls (proxy stage: minutes each)")
    if r["last_progress_line"]:
        lines.append(f"  last log line:    {r['last_progress_line']}")
    if r["missing"]:
        lines.append(f"  (missing: {', '.join(r['missing'])})")
    return "\n".join(lines)


def format_iterations(run_log: list[dict]) -> str:
    lines = ["| iter | parent | minibatch before -> after | accepted as |", "|---|---|---|---|"]
    for e in run_log:
        t = (e.get("tasks") or [{}])[0]
        before = e.get("subsample_scores") or t.get("subsample_scores") or []
        after = e.get("new_subsample_scores") or t.get("new_subsample_scores") or []
        acc = e.get("new_program_idx")
        lines.append(
            f"| {e.get('i')} | {e.get('selected_program_candidate')} | "
            f"{sum(before):.3f} -> {sum(after):.3f} | {acc if acc is not None else '-'} |"
        )
    return "\n".join(lines)

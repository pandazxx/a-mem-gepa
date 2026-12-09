"""Where do the LLMs fail to follow the format? Two failure points, two
sources of evidence, neither aggregated anywhere until now:

1. **Task model, during a build.** Every build's LLM calls are persisted as
   `build_trace.json` in the build cache (docs/decisions/0015), classified
   by prompt template. The vendored parsers (`llm_text_parsers.py`) never
   raise: a malformed note-construction reply triggers a "focused keywords"
   retry and then heuristics; a malformed evolution-decision reply is
   inferred from keywords or defaults to NO_EVOLUTION; malformed strengthen
   / update-neighbours replies degrade to "no links" / "no change". So the
   pipeline keeps going and the damage is invisible unless the responses
   are re-checked against the format each prompt demands. That is what
   `task_model_stats` does.

2. **Coach, proposing a rewrite.** A rewritten template that drops/invents a
   `{placeholder}` or breaks braces fails `validate_candidate` and scores 0
   without a build; the adapter logs "Invalid candidate ... scoring 0: [...]"
   and the iteration shows up in `run_log.json` with all-zero child scores.
   `coach_stats` counts both and classifies the problems.

Markers are the exact section headers the seed prompts demand
(`prompts/baseline_repro/*.txt`); a candidate that changes the output
format would be scored as malformed here *and* would be degraded by the
vendored parsers at run time, so the two agree on what counts as broken.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from amem_gepa.repro_injection import COMPONENTS, candidate_hash

# What each component's reply must contain for the vendored parser to get a
# usable result without falling back.
_MARKERS = {
    # a non-empty KEYWORDS section: something before the next header
    "note_construction": re.compile(r"KEYWORDS:\s*(?!CONTEXT:|TAGS:)\S"),
    "evolution_decision": re.compile(r"DECISION:\s*(NO_EVOLUTION|STRENGTHEN_AND_UPDATE|STRENGTHEN|UPDATE_NEIGHBOR)"),
    "evolution_strengthen": re.compile(r"CONNECTIONS:"),
    "evolution_update_neighbors": re.compile(r"NEIGHBOR\s*0\s*:"),
}

_PROBLEM_KINDS = (
    ("missing required placeholder", "missing placeholder"),
    ("unknown placeholder", "unknown placeholder"),
    ("FROZEN", "frozen component changed"),
    ("missing or empty prompt text", "empty template"),
)


def is_malformed(kind: str, response: str) -> bool | None:
    """True/False for a trained component's reply; None for kinds with no
    format check (QA, keyword query, fallback retry, unclassified)."""
    marker = _MARKERS.get(kind)
    if marker is None:
        return None
    return marker.search(response or "") is None


def trace_files_for(cache_dir: Path, cand_hash: str) -> list[Path]:
    """Every build_trace.json for a candidate hash, across cache signatures
    and the `-think` suffix (docs/decisions/0016, 0021)."""
    return sorted(cache_dir.glob(f"*/{cand_hash}*/*/build_trace.json"))


def task_model_stats(run_dir: Path, cache_dir: Path) -> dict:
    """Per-candidate and total counts of calls and malformed replies, from the
    build traces of every candidate in the run's candidates.json."""
    cands_path = run_dir / "candidates.json"
    if not cands_path.exists():
        return {"error": f"{cands_path} not found (written by GEPA each iteration)"}
    candidates = json.loads(cands_path.read_text())
    per_candidate = []
    totals: dict[str, Counter] = {"calls": Counter(), "malformed": Counter(), "failed": Counter()}
    error_kinds: Counter = Counter()
    builds_total = 0
    for idx, cand in enumerate(candidates):
        h = candidate_hash({k: cand[k] for k in COMPONENTS if k in cand})
        files = trace_files_for(cache_dir, h)
        calls: Counter = Counter()
        malformed: Counter = Counter()
        failed: Counter = Counter()
        for f in files:
            try:
                records = json.loads(f.read_text()).get("records", [])
            except (OSError, ValueError):
                continue
            for r in records:
                kind = r.get("kind", "other")
                calls[kind] += 1
                if r.get("error"):
                    # The call raised (e.g. Ollama "token repeat limit reached"
                    # after the vendored retries); the pipeline degraded silently.
                    failed[kind] += 1
                    error_kinds[_error_class(r["error"])] += 1
                elif is_malformed(kind, r.get("response", "")):
                    malformed[kind] += 1
        builds_total += len(files)
        totals["calls"].update(calls)
        totals["malformed"].update(malformed)
        totals["failed"].update(failed)
        per_candidate.append(
            {
                "idx": idx, "hash": h, "builds": len(files),
                "calls": dict(calls), "malformed": dict(malformed), "failed": dict(failed),
            }
        )
    return {
        "per_candidate": per_candidate,
        "builds": builds_total,
        "calls": dict(totals["calls"]),
        "malformed": dict(totals["malformed"]),
        "failed": dict(totals["failed"]),
        "error_classes": dict(error_kinds),
    }


def _error_class(message: str) -> str:
    m = message.lower()
    if "repeat limit" in m:
        return "ollama runaway-repetition abort"
    if "timeout" in m or "timed out" in m:
        return "timeout"
    if "status code: 5" in m or "500" in m:
        return "server 5xx"
    if "connection" in m:
        return "connection"
    return "other"


def coach_stats(run_dir: Path) -> dict:
    run_log = []
    if (run_dir / "run_log.json").exists():
        try:
            run_log = json.loads((run_dir / "run_log.json").read_text())
        except ValueError:
            run_log = []
    zero_children = 0
    for e in run_log:
        t = (e.get("tasks") or [{}])[0]
        after = e.get("new_subsample_scores") or t.get("new_subsample_scores") or []
        if after and all(float(s) == 0.0 for s in after):
            zero_children += 1
    invalid_lines = 0
    problems: Counter = Counter()
    log = run_dir / "amem_gepa.log"
    if log.exists():
        for line in log.read_text().splitlines():
            if "Invalid candidate" not in line:
                continue
            invalid_lines += 1
            matched = False
            for needle, label in _PROBLEM_KINDS:
                if needle in line:
                    problems[label] += 1
                    matched = True
            if not matched:
                problems["other"] += 1
    return {
        "iterations": len(run_log),
        "children_scored_zero": zero_children,
        "invalid_candidate_log_lines": invalid_lines,
        "problems": dict(problems),
    }


def format_report(task: dict, coach: dict) -> str:
    lines = ["COACH (rewritten templates)"]
    it = coach["iterations"]
    z = coach["children_scored_zero"]
    rate = f" ({z / it * 100:.0f}%)" if it else ""
    lines.append(f"  iterations: {it}; children scored 0 on their minibatch: {z}{rate}")
    lines.append(
        f"  'Invalid candidate' log lines: {coach['invalid_candidate_log_lines']}"
        + (f"  by kind: {coach['problems']}" if coach["problems"] else "")
    )
    lines.append("  (a 0-scored child is a template that failed validation and was never built;")
    lines.append("   the log line says which placeholder rule it broke)")
    lines.append("")
    lines.append("TASK MODEL (replies that the vendored parser could not use without falling back)")
    if "error" in task:
        lines.append(f"  {task['error']}")
        return "\n".join(lines)
    lines.append(f"  build traces found: {task['builds']} (across all candidates in candidates.json)")
    lines.append("  kind                        calls   malformed   rate     failed(raised)")
    for kind in list(_MARKERS) + sorted(k for k in task["calls"] if k not in _MARKERS):
        c = task["calls"].get(kind, 0)
        m = task["malformed"].get(kind)
        fl = task.get("failed", {}).get(kind, 0)
        if not c:
            continue
        rate = f"{m / c * 100:5.1f}%" if m is not None else "   n/a"
        lines.append(f"  {kind:26s} {c:6d}   {m if m is not None else '-':>9}   {rate}   {fl:>6}")
    if task.get("error_classes"):
        lines.append(f"  failed-call classes: {task['error_classes']}")
        lines.append("  (a failed note call becomes heuristic keywords; a failed evolution call becomes a no-op)")
    lines.append("  (keywords_fallback = the retry the pipeline issues after a malformed note reply;")
    lines.append("   its count should track note_construction's malformed count)")
    worst = sorted(
        (p for p in task["per_candidate"] if p["calls"].get("note_construction")),
        key=lambda p: p["malformed"].get("note_construction", 0) / max(1, p["calls"]["note_construction"]),
        reverse=True,
    )[:5]
    if worst:
        lines.append("  worst candidates by note_construction malformed rate:")
        for p in worst:
            c = p["calls"]["note_construction"]
            m = p["malformed"].get("note_construction", 0)
            lines.append(f"    candidate {p['idx']} ({p['hash'][:8]}): {m}/{c} = {m / c * 100:.1f}%  over {p['builds']} builds")
    return "\n".join(lines)

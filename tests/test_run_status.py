import json

from amem_gepa.run_status import collect, format_iterations, format_report


def _write(d, name, obj):
    (d / name).write_text(json.dumps(obj))


def test_collect_explains_builds_vs_budget(tmp_path):
    _write(tmp_path, "adapter_stats.json", {
        "builds_performed": 40, "build_cache_hits": 6, "builds_resumed": 0, "llm_calls": 70000,
        "questions_answered": 900, "metric_calls": 178, "build_seconds": 40 * 3600.0,
        "qa_seconds": 5000.0, "elapsed_seconds": 41 * 3600.0, "proxy_evaluations": 0,
    })  # fmt: skip
    _write(tmp_path, "run_log.json", [
        {"i": 0, "selected_program_candidate": 0, "subsample_ids": [1, 2, 3, 4], "subsample_scores": [0.3] * 4, "new_subsample_scores": [0.2] * 4},
        {"i": 1, "selected_program_candidate": 0, "subsample_ids": [5, 6, 7, 8], "subsample_scores": [0.3] * 4, "new_subsample_scores": [0.4] * 4, "new_program_idx": 1},
    ] + [{"i": i, "selected_program_candidate": 1, "subsample_ids": [1, 2, 3, 4], "subsample_scores": [0.3] * 4, "new_subsample_scores": [0.1] * 4} for i in range(2, 10)])  # fmt: skip
    _write(tmp_path, "stage.json", {"component": "evolution_decision", "seed_hash": "x", "proxy_mode": "none", "qa_temperature": 0.0})
    (tmp_path / "amem_gepa.log").write_text("2026-12-01 00:00:00,000 INFO [eval #9] ... | run: builds=40 | cache_hits=6\n")

    r = collect(tmp_path, budget=800)
    assert r["iterations"] == 10 and r["accepted"] == 1 and r["minibatch"] == 4
    assert r["avg_build_seconds"] == 3600.0
    assert r["remaining_calls"] == 622 and r["worst_case_remaining_builds"] == 622
    assert r["worst_case_remaining_seconds"] == 622 * 3600.0
    assert r["last_progress_line"].startswith("[eval #9]")
    assert not r["finished"] and r["missing"] == []

    text = format_report(r)
    assert "40 performed, 6 cache hits, avg 1h0m per build (98% of elapsed)" in text
    assert "iterations:       10 (4 groups each), 1 accepted (10%) at iterations [1]" in text
    assert "up to 622 child builds = ~25d22h0m" in text

    table = format_iterations(json.loads((tmp_path / "run_log.json").read_text()))
    assert "| 1 | 0 | 1.200 -> 1.600 | 1 |" in table


def test_collect_tolerates_missing_files(tmp_path):
    r = collect(tmp_path)
    assert r["missing"] == ["adapter_stats.json", "run_log.json", "stage.json"]
    assert "missing:" in format_report(r)

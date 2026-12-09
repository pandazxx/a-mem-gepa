import json

from amem_gepa.failure_stats import coach_stats, format_report, is_malformed, task_model_stats
from amem_gepa.repro_injection import candidate_hash

CAND = {
    "note_construction": "N {content}",
    "evolution_decision": "D {context}{content}{keywords}{nearest_neighbors_memories}",
    "evolution_strengthen": "S {content}{keywords}{nearest_neighbors_memories}",
    "evolution_update_neighbors": "U {content}{context}{nearest_neighbors_memories}{max_neighbor_idx}{neighbor_count}",
}


def test_is_malformed_matches_what_the_vendored_parsers_need():
    assert not is_malformed("note_construction", "KEYWORDS: a, b\nCONTEXT: x\nTAGS: t")
    assert is_malformed("note_construction", "Here are some thoughts about the content...")
    assert is_malformed("note_construction", "KEYWORDS:\nCONTEXT: x")  # empty keyword list
    assert not is_malformed("evolution_decision", "DECISION: STRENGTHEN_AND_UPDATE\nREASON: r")
    assert is_malformed("evolution_decision", "I think we should strengthen this.")
    assert not is_malformed("evolution_strengthen", "CONNECTIONS: 0, 2\nTAGS: a")
    assert is_malformed("evolution_update_neighbors", "NEIGHBOUR 0:\nCONTEXT: x")  # wrong spelling
    assert is_malformed("qa_answer", "anything") is None


def test_task_and_coach_stats_from_synthetic_run(tmp_path):
    run = tmp_path / "run"; run.mkdir()
    cache = tmp_path / "gepa_cache"
    (run / "candidates.json").write_text(json.dumps([CAND]))
    h = candidate_hash(CAND)
    build = cache / "ollama_qwen3.5-9b" / h / "conv-a_t3"; build.mkdir(parents=True)
    records = [
        {"kind": "note_construction", "prompt": "N ...", "response": "KEYWORDS: a\nCONTEXT: c\nTAGS: t", "temperature": 0.7},
        {"kind": "note_construction", "prompt": "N ...", "response": "no headers here", "temperature": 0.7},
        {"kind": "keywords_fallback", "prompt": "List exactly 5 keywords", "response": "a, b", "temperature": 0.3},
        {"kind": "evolution_decision", "prompt": "D ...", "response": "DECISION: NO_EVOLUTION\nREASON: r", "temperature": 0.7},
        {"kind": "evolution_decision", "prompt": "D ...", "response": "maybe link them?", "temperature": 0.7},
    ]
    (build / "build_trace.json").write_text(json.dumps({"conversation_id": "conv-a", "candidate_hash": h, "records": records}))
    (run / "run_log.json").write_text(json.dumps([
        {"i": 0, "subsample_scores": [0.3, 0.4], "new_subsample_scores": [0.0, 0.0]},
        {"i": 1, "subsample_scores": [0.3, 0.4], "new_subsample_scores": [0.5, 0.1]},
    ]))
    (run / "amem_gepa.log").write_text(
        "x WARNING Invalid candidate (1 problems), scoring 0: ['note_construction: missing required placeholder(s) {content}']\n"
    )

    task = task_model_stats(run, cache)
    assert task["builds"] == 1
    assert task["calls"] == {"note_construction": 2, "keywords_fallback": 1, "evolution_decision": 2}
    assert task["malformed"] == {"note_construction": 1, "evolution_decision": 1}
    coach = coach_stats(run)
    assert coach == {
        "iterations": 2,
        "children_scored_zero": 1,
        "invalid_candidate_log_lines": 1,
        "problems": {"missing placeholder": 1},
    }
    text = format_report(task, coach)
    assert "note_construction               2           1    50.0%" in text
    assert "children scored 0 on their minibatch: 1 (50%)" in text

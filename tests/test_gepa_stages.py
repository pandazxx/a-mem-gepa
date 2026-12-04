"""Tests for sequential single-prompt training (docs/decisions/0019): the
fixed component selector, the frozen-component guard, seed assembly, and an
end-to-end check against the installed gepa package that a run with the
selector never changes the frozen components."""

import types

import pytest
from gepa.core.adapter import EvaluationBatch

from amem_gepa.gepa_stages import (
    COMPONENT_ORDER,
    AllElementsImproveAcceptance,
    FixedComponentSelector,
    MaxIterationsStopper,
    changed_components,
    format_rescore,
    frozen_components,
    frozen_violations,
    load_seed_candidate,
    make_acceptance,
    parse_seed_override,
    rescore_candidates,
    worst_case_builds,
)
from amem_gepa.repro_injection import COMPONENTS

SEED = {name: f"{name} seed {{content}}" for name in COMPONENTS}


def test_component_order_covers_every_component_and_starts_with_note_construction():
    assert set(COMPONENT_ORDER) == set(COMPONENTS)
    assert COMPONENT_ORDER[0] == "note_construction"


def test_fixed_selector_always_returns_its_component_and_ignores_state():
    selector = FixedComponentSelector("note_construction")
    # gepa passes (state, trajectories, subsample_scores, candidate_idx, candidate);
    # none of it may influence the answer.
    for idx in range(3):
        assert selector(object(), [], [0.1], idx, dict(SEED)) == ["note_construction"]


def test_fixed_selector_rejects_unknown_component():
    with pytest.raises(ValueError, match="unknown component"):
        FixedComponentSelector("qa_answer")


def test_frozen_components_is_everything_but_the_target():
    frozen = frozen_components(SEED, "evolution_decision")
    assert set(frozen) == set(COMPONENTS) - {"evolution_decision"}
    assert all(frozen[k] == SEED[k] for k in frozen)


def test_frozen_violations_flag_only_changed_frozen_components():
    frozen = frozen_components(SEED, "note_construction")
    free_change = dict(SEED, note_construction="rewritten {content}")
    assert frozen_violations(free_change, frozen) == []

    bad = dict(free_change, evolution_strengthen="tampered {content}")
    problems = frozen_violations(bad, frozen)
    assert len(problems) == 1
    assert problems[0].startswith("evolution_strengthen:")
    assert "FROZEN" in problems[0] and "note_construction" in problems[0]

    assert frozen_violations(bad, {}) == [], "no frozen components -> nothing to violate"


def test_changed_components_lists_in_canonical_order():
    cand = dict(SEED, evolution_update_neighbors="x {content}", note_construction="y {content}")
    assert changed_components(cand, SEED) == ["note_construction", "evolution_update_neighbors"]
    assert changed_components(SEED, SEED) == []


def test_parse_seed_override():
    assert parse_seed_override("note_construction=prompts/note_construction.v1.txt") == (
        "note_construction",
        __import__("pathlib").Path("prompts/note_construction.v1.txt"),
    )
    with pytest.raises(ValueError):
        parse_seed_override("note_construction")
    with pytest.raises(ValueError):
        parse_seed_override("bogus=x.txt")
    with pytest.raises(ValueError):
        parse_seed_override("note_construction=")


def test_load_seed_candidate_layers_overrides_on_the_seed_dir(tmp_path):
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    for name, text in SEED.items():
        (seed_dir / f"{name}.txt").write_text(text)
    v1 = tmp_path / "note_construction.v1.txt"
    v1.write_text("stage-1 winner {content}")

    assert load_seed_candidate(seed_dir) == SEED
    layered = load_seed_candidate(seed_dir, {"note_construction": v1})
    assert layered["note_construction"] == "stage-1 winner {content}"
    assert {k: v for k, v in layered.items() if k != "note_construction"} == {
        k: v for k, v in SEED.items() if k != "note_construction"
    }


class _ToyAdapter:
    """Minimal GEPAAdapter: a candidate scores by the length of its
    note_construction text, so the proposer below always 'improves' it."""

    propose_new_texts = None

    def __init__(self):
        self.asked_to_update: list[list[str]] = []

    def evaluate(self, batch, candidate, capture_traces=False):
        score = min(len(candidate["note_construction"]) / 1000.0, 0.99)
        return EvaluationBatch(
            outputs=[None for _ in batch],
            scores=[score for _ in batch],
            trajectories=[{} for _ in batch] if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        self.asked_to_update.append(list(components_to_update))
        return {
            c: [{"Inputs": {}, "Generated Outputs": "", "Feedback": "make it longer"}]
            for c in components_to_update
        }


def test_gepa_run_with_fixed_selector_only_ever_touches_the_target_component(tmp_path):
    """End to end against the installed gepa: with FixedComponentSelector
    every reflective proposal asks about note_construction only, and every
    candidate in the pool keeps the other three components byte-identical to
    the seed -- the guarantee docs/decisions/0019 rests on."""
    import gepa

    adapter = _ToyAdapter()
    proposals: list[list[str]] = []

    def proposer(candidate, reflective_dataset, components_to_update):
        proposals.append(list(components_to_update))
        return {c: candidate[c] + " more" for c in components_to_update}

    result = gepa.optimize(
        seed_candidate=dict(SEED),
        trainset=list(range(4)),
        valset=list(range(3)),
        adapter=adapter,
        custom_candidate_proposer=proposer,
        module_selector=FixedComponentSelector("note_construction"),
        reflection_minibatch_size=1,
        max_metric_calls=40,
        run_dir=str(tmp_path / "run"),
        display_progress_bar=False,
        raise_on_exception=True,
        seed=0,
    )

    assert len(result.candidates) > 1, "the toy setup must accept at least one proposal"
    assert proposals and all(p == ["note_construction"] for p in proposals)
    assert all(p == ["note_construction"] for p in adapter.asked_to_update)
    frozen = frozen_components(SEED, "note_construction")
    for cand in result.candidates:
        assert frozen_violations(cand, frozen) == []
    assert changed_components(result.best_candidate, SEED) == ["note_construction"]


def test_gepa_default_round_robin_does_rotate_components(tmp_path):
    """Control for the test above: without the fixed selector gepa's default
    round-robin asks about different components across iterations, which is
    exactly what docs/decisions/0019 moves away from."""
    import gepa

    adapter = _ToyAdapter()
    proposals: list[list[str]] = []

    def proposer(candidate, reflective_dataset, components_to_update):
        proposals.append(list(components_to_update))
        return {c: candidate[c] + " more" for c in components_to_update}

    gepa.optimize(
        seed_candidate=dict(SEED),
        trainset=list(range(4)),
        valset=list(range(3)),
        adapter=adapter,
        custom_candidate_proposer=proposer,
        reflection_minibatch_size=1,
        max_metric_calls=40,
        run_dir=str(tmp_path / "run"),
        display_progress_bar=False,
        raise_on_exception=True,
        seed=0,
    )
    assert len({tuple(p) for p in proposals}) > 1


# ---------------------------------------------------------------------------
# docs/decisions/0022: acceptance on every group; fresh run-end re-score
# ---------------------------------------------------------------------------


def _proposal(before, after):
    return types.SimpleNamespace(subsample_scores_before=before, subsample_scores_after=after)


def test_all_elements_acceptance_requires_every_group_to_improve():
    acc = AllElementsImproveAcceptance()
    assert acc.should_accept(_proposal([0.4, 0.3], [0.5, 0.35]), None)
    # Sum improves (+0.2 - 0.1) but one group regressed: gepa's default would accept, this must not.
    assert not acc.should_accept(_proposal([0.4, 0.3], [0.6, 0.2]), None)
    assert not acc.should_accept(_proposal([0.4, 0.3], [0.4, 0.3]), None)
    assert not acc.should_accept(_proposal([], []), None)


def test_make_acceptance_maps_names():
    assert make_acceptance("sum") == "strict_improvement"
    assert isinstance(make_acceptance("all"), AllElementsImproveAcceptance)
    with pytest.raises(ValueError):
        make_acceptance("lucky")


def test_rescore_reevaluates_seed_and_top_k_and_ranks_by_fresh_score():
    calls = []

    class _Adapter:
        def evaluate(self, batch, candidate, capture_traces=False):
            calls.append(candidate["id"])
            # fresh scores: the seed is actually best; GEPA's "winner" (idx 2) was lucky
            fresh = {"seed": 0.40, "c1": 0.30, "c2": 0.35, "c3": 0.10}[candidate["id"]]
            return types.SimpleNamespace(scores=[fresh] * len(batch))

    candidates = [{"id": "seed"}, {"id": "c1"}, {"id": "c2"}, {"id": "c3"}]
    gepa_scores = [0.33, 0.36, 0.38, 0.20]  # GEPA's maxima over noisy draws
    rows = rescore_candidates(_Adapter(), candidates, gepa_scores, valset=[1, 2, 3], top_k=2)

    assert calls == ["seed", "c2", "c1"], "seed always, then top-k by GEPA score"
    assert [r["idx"] for r in rows] == [0, 2, 1], "ranked by fresh score"
    assert rows[0]["delta_vs_fresh_seed"] == 0.0
    assert rows[1]["delta_vs_fresh_seed"] == pytest.approx(-0.05)
    table = format_rescore(rows)
    assert "| 0 (seed) | 0.3300 | 0.4000 | +0.0000 |" in table


def test_max_iterations_stopper_reads_state_i():
    stop = MaxIterationsStopper(5)
    assert not stop(types.SimpleNamespace(i=4))
    assert stop(types.SimpleNamespace(i=5))
    assert stop(types.SimpleNamespace(i=9))


def test_worst_case_builds_is_every_metric_call_after_the_seed_val():
    # 800 calls, 138-question valset: 662 minibatch elements = 662 child builds
    assert worst_case_builds(800, 138, 2) == 662
    assert worst_case_builds(800, 138, 4) == 662  # minibatch size changes iterations, not builds
    assert worst_case_builds(100, 138, 2) == 0

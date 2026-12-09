"""Tests for the GEPA adapter (docs/decisions/0014, 0015) -- stubs the
vendored repro modules (same reasoning as test_paper_repro.py: the real
ones pull torch/sentence-transformers), and exercises evaluation grouping,
the build cache, scoring (incl. the adversarial direction), candidate
validation, and reflective-dataset attribution."""

import json
import logging
import sys
import types
from typing import ClassVar

import pytest

from amem_gepa.datasets.locomo import LoCoMoInstance, LoCoMoQuestionGroup, LoCoMoTurn
from amem_gepa.gepa_adapter import AMemGEPAAdapter
from amem_gepa.repro_injection import candidate_hash

CANDIDATE = {
    "note_construction": "NOTECON analyze: {content}",
    "evolution_decision": "EVODEC ctx={context} c={content} k={keywords} n={nearest_neighbors_memories}",
    "evolution_strengthen": "STRENGTH c={content} k={keywords} n={nearest_neighbors_memories}",
    "evolution_update_neighbors": (
        "UPDNEI c={content} ctx={context} n={nearest_neighbors_memories} "
        "max={max_neighbor_idx} count={neighbor_count}"
    ),
}

TURNS = [
    LoCoMoTurn(session=1, dia_id="D1:1", speaker="Alice", text="I adopted a dog named Rex", date_time="t1"),
    LoCoMoTurn(session=1, dia_id="D1:2", speaker="Bob", text="Rex loves the beach in June", date_time="t1"),
    LoCoMoTurn(session=2, dia_id="D2:1", speaker="Alice", text="We moved to Lisbon last month", date_time="t2"),
]


def _instance(question, gold, category=4, conv="conv-a", evidence=None, adversarial=None):
    return LoCoMoInstance(
        conversation_id=conv,
        turns=TURNS,
        question=question,
        gold_answer=gold,
        category=category,
        adversarial_answer=adversarial,
        evidence=evidence,
    )


class _EchoLLM:
    def get_completion(self, prompt, temperature=0.7):
        return "DECISION: NO_EVOLUTION\nREASON: fake"


class _FakeRetriever:
    def save(self, path, embeddings_path):
        from pathlib import Path

        Path(path).write_text("retriever")
        Path(embeddings_path).write_text("embeddings")

    def load(self, path, embeddings_path):
        return self

    def load_from_local_memory(self, memories, model_name):
        return self


class _FakeMemorySystem:
    def __init__(self):
        self.memories = {}
        self.retriever = _FakeRetriever()
        self.llm_controller = types.SimpleNamespace(llm=_EchoLLM())
        self.evo_cnt = 0


class _FakeAgent:
    """Mimics RobustAdvancedMemAgent's surface: reads the (stubbed)
    memory_layer_robust module's prompt constants at call time -- so these
    tests exercise real prompt injection end to end, not just the wrapper."""

    instances: ClassVar[list] = []
    answers: ClassVar[dict] = {}  # question -> canned prediction
    context_mode = "all"  # "all": every stored memory in raw_context; "empty": none
    fail_build = False
    # Simulates the process dying partway through a build: raises once this
    # many turns have been added *in this agent instance*.
    fail_after_turns: ClassVar[int | None] = None

    def __init__(self, model, backend, retrieve_k, temperature_c5):
        self.model = model
        self.backend = backend
        self.retrieve_k = retrieve_k
        self.temperature_c5 = temperature_c5
        self.memory_system = _FakeMemorySystem()
        self.retriever_llm = types.SimpleNamespace(llm=_EchoLLM())
        self.added = []
        self.answer_args = []
        _FakeAgent.instances.append(self)

    def add_memory(self, content, time=None):
        if _FakeAgent.fail_build:
            raise RuntimeError("backend exploded")
        limit = _FakeAgent.fail_after_turns
        if limit is not None and len(self.added) >= limit:
            raise RuntimeError("killed mid-build")
        mlr = sys.modules["memory_layer_robust"]
        llm = self.memory_system.llm_controller.llm  # RecordingLLM after adapter wrap
        llm.get_completion(mlr.ANALYZE_CONTENT_PROMPT.format(content=content))
        if self.added:
            llm.get_completion(
                mlr.EVOLUTION_DECISION_PROMPT.format(
                    context="ctx",
                    content=content,
                    keywords="[]",
                    nearest_neighbors_memories="\n".join(self.added),
                )
            )
        self.added.append(content)
        self.memory_system.memories[f"note-{len(self.memory_system.memories) + 1}"] = content
        self.memory_system.evo_cnt += 1

    def answer_question(self, question, category, answer):
        self.answer_args.append((question, category, answer))
        self.retriever_llm.llm.get_completion(
            f"Given the following question, generate several keywords separated by commas.\n\nQuestion: {question}\n\nKeywords:"
        )
        stored = list(self.memory_system.memories.values())
        raw_context = "" if _FakeAgent.context_mode == "empty" else "memory content: " + " ".join(stored)
        prediction = self.memory_system.llm_controller.llm.get_completion(
            f"Based on the context: {raw_context}, answer the following question. {question}"
        )
        return prediction, "user prompt", raw_context


class _AnswerFromTable(_EchoLLM):
    """The QA-answer call returns the canned answer for the question
    embedded in the prompt; everything else gets the echo default."""

    def get_completion(self, prompt, temperature=0.7):
        if prompt.startswith("Based on the context:"):
            for question, prediction in _FakeAgent.answers.items():
                if question in prompt:
                    return prediction
            return "dunno"
        return super().get_completion(prompt, temperature=temperature)


@pytest.fixture
def fake_repro(monkeypatch, tmp_path):
    _FakeAgent.instances = []
    _FakeAgent.answers = {}
    _FakeAgent.context_mode = "all"
    _FakeAgent.fail_build = False
    _FakeAgent.fail_after_turns = None

    fake_tar = types.ModuleType("test_advanced_robust")
    fake_tar.RobustAdvancedMemAgent = _FakeAgent

    fake_mlr = types.ModuleType("memory_layer_robust")
    fake_mlr.ANALYZE_CONTENT_PROMPT = "ORIGINAL ANALYZE {content}"
    fake_mlr.EVOLUTION_DECISION_PROMPT = "ORIGINAL DECISION {context}{content}{keywords}{nearest_neighbors_memories}"
    fake_mlr.STRENGTHEN_DETAILS_PROMPT = "ORIGINAL STRENGTHEN {content}{keywords}{nearest_neighbors_memories}"
    fake_mlr.UPDATE_NEIGHBORS_PROMPT = (
        "ORIGINAL UPDATE {content}{context}{nearest_neighbors_memories}{max_neighbor_idx}{neighbor_count}"
    )
    fake_mlr.FOCUSED_KEYWORDS_PROMPT = "ORIGINAL FOCUSED {content}"

    fake_utils = types.ModuleType("utils")
    fake_utils.calculate_metrics = lambda prediction, reference: {
        "f1": 1.0 if prediction.strip() == reference.strip() else 0.0
    }

    fake_parsers = types.ModuleType("llm_text_parsers")
    fake_parsers.parse_plain_text_answer = lambda response: response

    monkeypatch.setitem(sys.modules, "test_advanced_robust", fake_tar)
    monkeypatch.setitem(sys.modules, "memory_layer_robust", fake_mlr)
    monkeypatch.setitem(sys.modules, "utils", fake_utils)
    monkeypatch.setitem(sys.modules, "llm_text_parsers", fake_parsers)

    def make_adapter(**kwargs):
        defaults = {
            "backend": "openai",
            "model": "gpt-4o-mini",
            "cache_dir": tmp_path / "gepa_cache",
            "ensure_nltk": False,  # no network in unit tests; covered by its own test below
            "health_check": False,  # fakes don't answer READY; covered by its own tests below
        }
        defaults.update(kwargs)
        return AMemGEPAAdapter(**defaults)

    # QA-answer calls route through the memory system's controller; give
    # every fake agent the canned-answer LLM instead of the echo default.
    original_init = _FakeMemorySystem.__init__

    def init_with_answers(self):
        original_init(self)
        self.llm_controller = types.SimpleNamespace(llm=_AnswerFromTable())

    monkeypatch.setattr(_FakeMemorySystem, "__init__", init_with_answers)

    return make_adapter


def test_evaluate_builds_once_per_conversation_and_shapes_outputs(fake_repro):
    adapter = fake_repro()
    group = LoCoMoQuestionGroup(
        conversation_id="conv-a",
        turns=TURNS,
        questions=[_instance("Q1", "Rex"), _instance("Q2", "Lisbon")],
    )
    single = _instance("Q3", "June")
    _FakeAgent.answers = {"Q1": "Rex", "Q2": "wrong", "Q3": "June"}

    batch = adapter.evaluate([group, single], CANDIDATE, capture_traces=True)

    assert len(_FakeAgent.instances) == 1, "one memory build serves the whole conversation"
    assert _FakeAgent.instances[0].added == [
        "Speaker Alicesays : I adopted a dog named Rex",
        "Speaker Bobsays : Rex loves the beach in June",
        "Speaker Alicesays : We moved to Lisbon last month",
    ]
    assert batch.scores == [pytest.approx(0.5), pytest.approx(1.0)]  # group mean, single
    assert batch.outputs[0] == ["Rex", "wrong"]
    assert batch.outputs[1] == "June"
    assert batch.num_metric_calls == 2
    assert adapter.builds_performed == 1
    assert batch.trajectories[0].build_records, "construction/evolution calls must be traced"
    kinds = {r.kind for r in batch.trajectories[0].build_records}
    assert kinds == {"note_construction", "evolution_decision"}
    # Injection reached the (stubbed) vendored namespace: the recorded
    # prompts are the candidate's templates, not the originals.
    assert all(not r.prompt.startswith("ORIGINAL") for r in batch.trajectories[0].build_records)


def test_second_evaluation_hits_the_cache_and_keeps_traces(fake_repro, tmp_path):
    _FakeAgent.answers = {"Q1": "Rex"}
    item = _instance("Q1", "Rex")

    adapter1 = fake_repro()
    adapter1.evaluate([item], CANDIDATE)
    assert adapter1.builds_performed == 1

    # Fresh adapter (fresh process in real life), same cache dir.
    adapter2 = fake_repro()
    batch = adapter2.evaluate([item], CANDIDATE, capture_traces=True)

    assert adapter2.builds_performed == 0
    assert adapter2.build_cache_hits == 1
    second_agent = _FakeAgent.instances[-1]
    assert second_agent.added == [], "cache hit must not replay the conversation"
    assert batch.trajectories[0].build_cache_hit
    assert batch.trajectories[0].build_records, "persisted build trace must survive the cache hit"
    assert batch.scores == [pytest.approx(1.0)]


def test_different_candidate_forces_a_rebuild(fake_repro):
    _FakeAgent.answers = {"Q1": "Rex"}
    item = _instance("Q1", "Rex")
    adapter = fake_repro()

    adapter.evaluate([item], CANDIDATE)
    changed = dict(CANDIDATE, note_construction="NOTECON v2: {content}")
    adapter.evaluate([item], changed)

    assert adapter.builds_performed == 2, "a mutated candidate invalidates the memory cache"


def test_invalid_candidate_scores_zero_without_building(fake_repro):
    adapter = fake_repro()
    broken = dict(CANDIDATE, evolution_decision="EVODEC missing everything")
    item = _instance("Q1", "Rex")

    batch = adapter.evaluate([item], broken, capture_traces=True)

    assert batch.scores == [0.0]
    assert _FakeAgent.instances == [], "invalid template must not spend a build"
    assert batch.trajectories[0].validation_errors

    dataset = adapter.make_reflective_dataset(broken, batch, ["evolution_decision", "note_construction"])
    assert set(dataset) == {"evolution_decision", "note_construction"}
    feedback = dataset["evolution_decision"][0]["Feedback"]
    assert "invalid" in feedback and "CONSTRAINT" in feedback and "{nearest_neighbors_memories}" in feedback


def test_adversarial_scoring_refusal_direction(fake_repro):
    adapter = fake_repro()
    refused = _instance("Q-adv-1", None, category=5, adversarial="Rex hates water", evidence=None)
    trapped = _instance("Q-adv-2", None, category=5, adversarial="Rex hates water", evidence=None)
    _FakeAgent.answers = {"Q-adv-1": "Not mentioned in the conversation", "Q-adv-2": "Rex hates water"}

    batch = adapter.evaluate([refused, trapped], CANDIDATE)

    assert batch.scores == [pytest.approx(1.0), pytest.approx(0.0)]
    # The trap text is passed through as the multiple-choice option.
    assert _FakeAgent.instances[0].answer_args[0] == ("Q-adv-1", 5, "Rex hates water")


def test_adversarial_scoring_paper_direction_is_selectable(fake_repro):
    adapter = fake_repro(adversarial_scoring="paper")
    trapped = _instance("Q-adv", None, category=5, adversarial="Rex hates water")
    _FakeAgent.answers = {"Q-adv": "Rex hates water"}

    batch = adapter.evaluate([trapped], CANDIDATE)

    assert batch.scores == [pytest.approx(1.0)], "paper mode scores against the trap text"


def test_build_failure_degrades_to_zero_scores_not_an_exception(fake_repro):
    adapter = fake_repro()
    _FakeAgent.fail_build = True
    item = _instance("Q1", "Rex")

    batch = adapter.evaluate([item], CANDIDATE, capture_traces=True)

    assert batch.scores == [0.0]
    assert "backend exploded" in batch.trajectories[0].error
    assert "memory build failed" in batch.trajectories[0].questions[0].error


def test_reflective_dataset_attributes_unretrieved_evidence(fake_repro):
    adapter = fake_repro()
    _FakeAgent.context_mode = "empty"  # nothing retrieved -> evidence missing from context
    group = LoCoMoQuestionGroup(
        conversation_id="conv-a",
        turns=TURNS,
        questions=[_instance("Where did they move?", "Lisbon", evidence=["D2:1"])],
    )
    _FakeAgent.answers = {"Where did they move?": "no idea"}

    batch = adapter.evaluate([group], CANDIDATE, capture_traces=True)
    assert batch.scores == [pytest.approx(0.0)]
    qt = batch.trajectories[0].questions[0]
    assert qt.evidence_turn_texts == ["We moved to Lisbon last month"]
    assert qt.evidence_retrieved == [False]

    dataset = adapter.make_reflective_dataset(CANDIDATE, batch, ["note_construction", "evolution_decision"])

    nc = dataset["note_construction"]
    assert nc, "the failed question's evidence turn was note-constructed -- must yield an example"
    assert "We moved to Lisbon last month" in nc[0]["Inputs"]["turn_content (the {content} input)"]
    assert "NOT among the retrieved" in nc[0]["Feedback"]
    assert "CONSTRAINT" in nc[0]["Feedback"]

    evo = dataset["evolution_decision"]
    assert evo, "the evolution step that processed the evidence turn must yield an example"
    assert "did not make the memory reachable" in evo[0]["Feedback"]


def test_reflective_dataset_falls_back_to_aggregate_example(fake_repro):
    adapter = fake_repro()
    # No evidence annotations at all -> no per-call attribution possible.
    group = LoCoMoQuestionGroup(
        conversation_id="conv-a",
        turns=TURNS,
        questions=[_instance("Q1", "Rex"), _instance("Q2", "Lisbon")],
    )
    _FakeAgent.answers = {"Q1": "wrong", "Q2": "also wrong"}

    batch = adapter.evaluate([group], CANDIDATE, capture_traces=True)
    dataset = adapter.make_reflective_dataset(CANDIDATE, batch, ["evolution_strengthen"])

    examples = dataset["evolution_strengthen"]
    assert len(examples) == 1
    assert "single_hop" in examples[0]["Feedback"], "aggregate feedback must include per-category scores"
    assert "CONSTRAINT" in examples[0]["Feedback"]


def test_truncated_and_full_builds_do_not_share_cache(fake_repro):
    adapter = fake_repro()
    _FakeAgent.answers = {"Q1": "Rex"}
    full = _instance("Q1", "Rex")
    truncated = LoCoMoInstance(
        conversation_id="conv-a",
        turns=TURNS[:1],
        question="Q1",
        gold_answer="Rex",
        category=4,
    )

    adapter.evaluate([full], CANDIDATE)
    adapter.evaluate([truncated], CANDIDATE)

    assert adapter.builds_performed == 2, "different turn counts are different memory states"
    assert adapter.build_cache_hits == 0
    assert _FakeAgent.instances[1].added == ["Speaker Alicesays : I adopted a dog named Rex"]

    # Same truncation again: now it's a legitimate cache hit.
    adapter2 = fake_repro()
    adapter2.evaluate([truncated], CANDIDATE)
    assert adapter2.build_cache_hits == 1


def _group(question="Where is Rex?", gold="beach"):
    _FakeAgent.answers[question] = gold
    return LoCoMoQuestionGroup(
        conversation_id="conv-a", turns=TURNS, questions=[_instance(question, gold)]
    )


def test_interrupted_build_resumes_from_its_last_turn_checkpoint(fake_repro):
    """docs/decisions/0017: a build killed mid-conversation continues from the
    last checkpoint, not from turn 0, and keeps the pre-interruption trace."""
    adapter = fake_repro(checkpoint_every_turns=1)
    group = _group()
    build_dir = adapter.build_cache_dir / candidate_hash(CANDIDATE) / f"conv-a_t{len(TURNS)}"
    partial_state = build_dir / "partial" / "state.pkl"

    _FakeAgent.fail_after_turns = 2  # dies while processing turn 3 of 3
    first = adapter.evaluate([group], CANDIDATE, capture_traces=True)
    assert first.scores == [0.0]
    assert "killed mid-build" in (first.trajectories[0].error or "")
    assert partial_state.exists(), "checkpoints after turns 1 and 2 should have been written"
    assert adapter.builds_performed == 0

    _FakeAgent.fail_after_turns = None
    second = adapter.evaluate([group], CANDIDATE, capture_traces=True)
    resumed_agent = _FakeAgent.instances[-1]
    replayed = [c.split(" : ")[1] for c in resumed_agent.added]
    assert replayed == [TURNS[2].text], "only the remaining turn replays"
    assert len(resumed_agent.memory_system.memories) == 3
    assert resumed_agent.memory_system.evo_cnt == 3, "evolution counter restored from checkpoint"
    assert second.scores == [1.0]
    kinds = [r.kind for r in second.trajectories[0].build_records]
    assert kinds.count("note_construction") == 3, "records from before the interruption survive"
    assert not partial_state.exists(), "a finished build discards its partial checkpoint"
    assert adapter.builds_resumed == 1
    assert adapter.builds_performed == 1


def test_unusable_build_checkpoint_falls_back_to_a_full_rebuild(fake_repro):
    adapter = fake_repro(checkpoint_every_turns=1)
    group = _group()
    build_dir = adapter.build_cache_dir / candidate_hash(CANDIDATE) / f"conv-a_t{len(TURNS)}"
    partial_dir = build_dir / "partial"
    partial_dir.mkdir(parents=True)
    (partial_dir / "state.pkl").write_bytes(b"not a pickle")

    result = adapter.evaluate([group], CANDIDATE)

    assert result.scores == [1.0]
    assert [c.split(" : ")[1] for c in _FakeAgent.instances[-1].added] == [t.text for t in TURNS]
    assert adapter.builds_resumed == 0
    assert not (partial_dir / "state.pkl").exists()


def test_ollama_backend_forces_think_false_like_the_reproduction_does(fake_repro, monkeypatch):
    """docs/decisions/0016's think=False patch must apply to GEPA rollouts
    too, or qwen3.5:9b would run with thinking on here and off in the
    baseline it is compared against."""
    seen = []
    fake_ollama = types.ModuleType("ollama")

    def chat(*args, **kwargs):
        seen.append(kwargs)
        return {"message": {"content": "ok"}}

    fake_ollama.chat = chat
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    fake_repro(backend="ollama", model="qwen3.5:9b")
    sys.modules["ollama"].chat(model="qwen3.5:9b", messages=[])

    assert seen[0]["think"] is False


def test_non_ollama_backend_never_imports_ollama(fake_repro, monkeypatch):
    monkeypatch.setitem(sys.modules, "ollama", None)  # import would raise ImportError
    fake_repro(backend="openai", model="gpt-4o-mini")


def test_run_stats_persist_and_reload_for_a_resumed_run(fake_repro, tmp_path):
    stats_path = tmp_path / "run" / "adapter_stats.json"
    adapter = fake_repro(stats_path=stats_path, max_metric_calls=10)
    adapter.evaluate([_group()], CANDIDATE)

    saved = json.loads(stats_path.read_text())
    assert saved["builds_performed"] == 1
    assert saved["metric_calls"] == 1
    assert saved["questions_answered"] == 1

    resumed = fake_repro(stats_path=stats_path, max_metric_calls=10)
    assert resumed.builds_performed == 1
    assert resumed.metric_calls == 1
    line = resumed.run_progress_line()
    assert "metric_calls=1/10" in line
    assert "ETA~" in line
    assert resumed.eta_seconds() is not None


def test_progress_lines_are_logged_for_builds_questions_and_the_run(fake_repro, caplog):
    caplog.set_level(logging.INFO, logger="amem_gepa.gepa_adapter")
    adapter = fake_repro(log_every=1)
    adapter.evaluate([_group()], CANDIDATE)

    text = caplog.text
    assert f"memory-build: {len(TURNS)}/{len(TURNS)}" in text
    assert "ETA=" in text
    assert "QA: 1/1" in text
    assert "[eval #1] 1 items: 1 builds, 0 cache hits, 1 questions" in text
    assert "run: builds=1" in text


def test_adapter_downloads_nltk_scoring_data_up_front(fake_repro, monkeypatch):
    """The vendored calculate_metrics needs nltk's punkt_tab at call time;
    the first real smoke run failed on the first scored question, after a
    full build. The adapter must run the same pre-flight `just reproduce`
    does, at construction time, before any build."""
    import amem_gepa.gepa_adapter as mod

    calls = []
    monkeypatch.setattr(mod, "ensure_nltk_data", lambda: calls.append(1))

    fake_repro(ensure_nltk=True)
    assert calls == [1]


def test_adapter_exposes_the_optional_gepa_protocol_hook_as_none(fake_repro):
    """gepa's ReflectiveMutationProposer does `adapter.propose_new_texts is
    not None` with plain attribute access; a missing attribute (not None)
    made every reflection step fail and the smoke run propose nothing."""
    adapter = fake_repro()
    assert adapter.propose_new_texts is None


def test_frozen_component_change_scores_zero_without_building(fake_repro):
    """docs/decisions/0019: in a single-component run the adapter refuses
    any candidate that differs from the seed on a frozen component -- no
    build is spent, and the reflective dataset says which component and
    which one was allowed to change."""
    from amem_gepa.gepa_stages import frozen_components

    adapter = fake_repro(frozen_components=frozen_components(CANDIDATE, "note_construction"))
    tampered = dict(CANDIDATE, evolution_decision=CANDIDATE["evolution_decision"] + " tampered")
    item = _instance("Q1", "Rex")

    batch = adapter.evaluate([item], tampered, capture_traces=True)

    assert batch.scores == [0.0]
    assert _FakeAgent.instances == [], "a frozen-component violation must not spend a build"
    assert any("evolution_decision" in p and "FROZEN" in p for p in batch.trajectories[0].validation_errors)
    dataset = adapter.make_reflective_dataset(tampered, batch, ["note_construction"])
    feedback = dataset["note_construction"][0]["Feedback"]
    assert "FROZEN" in feedback and "only note_construction may change" in feedback


def test_changing_only_the_free_component_builds_normally_under_a_freeze(fake_repro):
    from amem_gepa.gepa_stages import frozen_components

    adapter = fake_repro(frozen_components=frozen_components(CANDIDATE, "note_construction"))
    _FakeAgent.answers["Q1"] = "Rex"
    child = dict(CANDIDATE, note_construction="REWRITTEN analyze: {content}")

    batch = adapter.evaluate([_instance("Q1", "Rex")], child, capture_traces=True)

    assert batch.scores == [1.0]
    assert len(_FakeAgent.instances) == 1
    assert adapter.builds_performed == 1
    # The seed itself (nothing changed) is of course also allowed.
    assert adapter.evaluate([_instance("Q1", "Rex")], dict(CANDIDATE)).scores == [1.0]


def test_build_for_conversation_rejects_frozen_violations_loudly(fake_repro):
    from amem_gepa.gepa_stages import frozen_components

    adapter = fake_repro(frozen_components=frozen_components(CANDIDATE, "note_construction"))
    tampered = dict(CANDIDATE, evolution_strengthen=CANDIDATE["evolution_strengthen"] + " x")
    with pytest.raises(ValueError, match="FROZEN"):
        adapter.build_for_conversation(tampered, "conv-a", TURNS)


def test_task_thinking_is_forwarded_to_ollama_and_keys_a_separate_cache(fake_repro, monkeypatch, tmp_path):
    """docs/decisions/0021: `paper_repro.thinking` reaches ollama.chat as
    think=True, and builds made with thinking on never share a cache entry
    with thinking-off builds of the same candidate."""
    seen = []
    fake_ollama = types.ModuleType("ollama")

    def chat(*args, **kwargs):
        seen.append(kwargs)
        return {"message": {"content": "ok"}}

    fake_ollama.chat = chat
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    thinking = fake_repro(backend="ollama", model="qwen3.5:9b", task_think=True)
    sys.modules["ollama"].chat(model="qwen3.5:9b", messages=[])
    assert seen[-1]["think"] is True

    plain = fake_repro(backend="ollama", model="qwen3.5:9b", task_think=False)
    sys.modules["ollama"].chat(model="qwen3.5:9b", messages=[])
    assert seen[-1]["think"] is False, "the last adapter constructed decides the default"

    h = candidate_hash(CANDIDATE)
    assert thinking._cache_paths(h, "conv-a", 3)["dir"].parent.name == f"{h}-think"
    assert plain._cache_paths(h, "conv-a", 3)["dir"].parent.name == h
    # Both live under the backend/model signature dir (PR #16).
    assert thinking._cache_paths(h, "conv-a", 3)["dir"].parent.parent == thinking.build_cache_dir


def _fake_ollama(monkeypatch):
    """backend='ollama' installs the think=False patch, which imports the
    optional `ollama` package; stub it so these tests don't depend on it."""
    mod = types.ModuleType("ollama")
    mod.chat = lambda *a, **k: {"message": {"content": ""}}
    monkeypatch.setitem(sys.modules, "ollama", mod)


def test_build_cache_is_keyed_by_backend_and_model(fake_repro, monkeypatch):
    """Same prompts under a different task model build a different memory;
    they must not share a cache entry (the k-sweep had this bug, PR #7)."""
    from amem_gepa.gepa_adapter import build_cache_signature

    _fake_ollama(monkeypatch)

    assert build_cache_signature("ollama", "qwen3.5:9b") == "ollama_qwen3.5-9b"
    assert build_cache_signature("openai", "openai/gpt-4o-mini") == "openai_openai-gpt-4o-mini"

    a = fake_repro(backend="ollama", model="qwen3.5:9b")
    group = _group()
    a.evaluate([group], CANDIDATE)
    build_dir = a.build_cache_dir / candidate_hash(CANDIDATE) / f"conv-a_t{len(TURNS)}"
    assert a.build_cache_dir == a.cache_dir / "ollama_qwen3.5-9b"
    assert (build_dir / "memories.pkl").exists()
    assert json.loads((build_dir / "build_meta.json").read_text())["model"] == "qwen3.5:9b"

    b = fake_repro(backend="ollama", model="llama3.2:1b")  # same cache_dir, other model
    b.evaluate([group], CANDIDATE)
    assert b.builds_performed == 1 and b.build_cache_hits == 0, "another model must rebuild"

    c = fake_repro(backend="ollama", model="qwen3.5:9b")
    c.evaluate([group], CANDIDATE)
    assert c.builds_performed == 0 and c.build_cache_hits == 1


def test_cache_entry_with_foreign_meta_is_ignored(fake_repro, monkeypatch):
    _fake_ollama(monkeypatch)
    a = fake_repro(backend="ollama", model="qwen3.5:9b")
    group = _group()
    a.evaluate([group], CANDIDATE)
    meta_path = a.build_cache_dir / candidate_hash(CANDIDATE) / f"conv-a_t{len(TURNS)}" / "build_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["model"] = "something-else"
    meta_path.write_text(json.dumps(meta))

    b = fake_repro(backend="ollama", model="qwen3.5:9b")
    b.evaluate([group], CANDIDATE)
    assert b.builds_performed == 1 and b.build_cache_hits == 0


def test_legacy_cache_layout_is_detected_and_migrated(fake_repro, tmp_path, caplog, monkeypatch):
    from amem_gepa.gepa_adapter import legacy_cache_entries, migrate_legacy_cache

    _fake_ollama(monkeypatch)

    cache = tmp_path / "gepa_cache"
    h = candidate_hash(CANDIDATE)
    legacy_build = cache / h / f"conv-a_t{len(TURNS)}"
    legacy_build.mkdir(parents=True)
    (legacy_build / "memories.pkl").write_bytes(b"x")
    (cache / "not-a-hash").mkdir()

    assert [p.name for p in legacy_cache_entries(cache)] == [h]
    caplog.set_level(logging.WARNING, logger="amem_gepa.gepa_adapter")
    fake_repro(backend="ollama", model="qwen3.5:9b", cache_dir=cache)
    assert "legacy build-cache entries" in caplog.text
    assert "just migrate-gepa-cache ollama qwen3.5:9b --yes" in caplog.text

    moved = migrate_legacy_cache(cache, "ollama", "qwen3.5:9b")
    assert moved == [(cache / h, cache / "ollama_qwen3.5-9b" / h)]
    assert not (cache / h).exists()
    meta = json.loads((cache / "ollama_qwen3.5-9b" / h / f"conv-a_t{len(TURNS)}" / "build_meta.json").read_text())
    assert meta["model"] == "qwen3.5:9b" and meta["conversation_id"] == "conv-a" and meta["n_turns"] == len(TURNS)
    assert legacy_cache_entries(cache) == []
    # Second run is a no-op and never overwrites.
    (cache / h).mkdir()
    assert migrate_legacy_cache(cache, "ollama", "qwen3.5:9b") == []


# ---------------------------------------------------------------------------
# task-model health guard (docs/decisions/0022 addendum)
# ---------------------------------------------------------------------------


class _HealthLLM(_AnswerFromTable):
    """Answers the canary with whatever `reply` is set to."""

    reply: ClassVar[str] = "READY"

    def get_completion(self, prompt, temperature=0.7):
        if prompt.startswith("Reply with exactly one word"):
            return _HealthLLM.reply
        return super().get_completion(prompt, temperature=temperature)


def _with_health_llm(monkeypatch):
    original_init = _FakeMemorySystem.__init__

    def init(self):
        original_init(self)
        self.llm_controller = types.SimpleNamespace(llm=_HealthLLM())

    monkeypatch.setattr(_FakeMemorySystem, "__init__", init)


def test_health_guard_passes_on_ready_and_builds_normally(fake_repro, monkeypatch, tmp_path):
    from amem_gepa.gepa_adapter import looks_degenerate

    assert not looks_degenerate("READY")
    assert looks_degenerate("/" * 80)
    assert looks_degenerate("Thinking..." + "/" * 100)

    _with_health_llm(monkeypatch)
    _HealthLLM.reply = "READY"
    adapter = fake_repro(health_check=True, stats_path=tmp_path / "run" / "adapter_stats.json")
    out = adapter.evaluate([_group()], CANDIDATE)
    assert out.scores == [1.0]
    assert adapter.builds_performed == 1
    assert adapter.health_checks >= 2  # evaluate + fresh build
    assert adapter.health_failures == 0
    assert not (tmp_path / "run" / "gepa.stop").exists()


def test_health_guard_refuses_to_build_or_cache_garbage_and_stops_the_run(fake_repro, monkeypatch, tmp_path):
    from amem_gepa.gepa_adapter import TaskModelUnhealthy

    _with_health_llm(monkeypatch)
    _HealthLLM.reply = "Thinking...\n" + "/" * 120  # the driver-mismatch symptom
    adapter = fake_repro(health_check=True, stats_path=tmp_path / "run" / "adapter_stats.json")
    with pytest.raises(TaskModelUnhealthy):
        adapter.evaluate([_group()], CANDIDATE)
    assert adapter.builds_performed == 0
    assert not list((adapter.cache_dir).rglob("memories.pkl")), "nothing cached"
    assert "unhealthy" in (tmp_path / "run" / "gepa.stop").read_text()

    _HealthLLM.reply = "Sure! What would you like to talk about?"  # alive but not following instructions
    adapter2 = fake_repro(health_check=True)
    with pytest.raises(TaskModelUnhealthy):
        adapter2.evaluate([_group()], CANDIDATE)


def test_health_guard_can_be_disabled(fake_repro, monkeypatch):
    _with_health_llm(monkeypatch)
    _HealthLLM.reply = "/" * 80
    adapter = fake_repro(health_check=False)
    assert adapter.evaluate([_group()], CANDIDATE).scores == [1.0]

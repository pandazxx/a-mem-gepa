"""GEPAAdapter optimizing the paper-reproduction pipeline's four memory
prompts (docs/decisions/0014, superseding 0002's two-prompt/library-pipeline
plan; docs/decisions/0015 for the training method).

Candidate components (see repro_injection.COMPONENT_TO_CONSTANT):
    note_construction, evolution_decision, evolution_strengthen,
    evolution_update_neighbors

The system under test is external/agentic-memory-repro's own code
(RobustAdvancedMemAgent), with the candidate's prompts swapped in at runtime
via repro_injection.injected_prompts -- retrieval (generate_query_llm), the
category-specific QA prompts, and all parsers stay frozen, so a score
difference between candidates is attributable to memory management only
(docs/decisions/0006's isolation argument, extended in 0014).

Cost model (docs/decisions/0015): the unit of cost is one memory *build* --
replaying a whole conversation through the candidate's prompts (~45 min /
~$0.35 on GPT-4o-mini, per docs/experiments/002's calibration). Questions
against an already-built memory are ~3 orders of magnitude cheaper. evaluate()
therefore groups its batch by conversation (one build each) and caches builds
on disk keyed by (candidate hash, conversation id), so re-evaluating a
candidate -- Pareto re-checks, resumed runs, the parent side of a minibatch
comparison -- costs zero builds.

Single-component runs (docs/decisions/0019): `frozen_components` holds the
seed's text for the three prompts a stage is NOT optimizing; any candidate
that differs on one of them scores 0 without a build. gepa_stages.py has
the selector that keeps GEPA from proposing such a candidate in the first
place.

Interface confirmed against the installed gepa package (gepa/core/adapter.py,
a Protocol): evaluate() returns EvaluationBatch(outputs, scores,
trajectories); scores are summed for minibatch acceptance and averaged over
the valset for Pareto tracking. Not thread-safe: injected_prompts patches
module-level state in the vendored code (GEPA's engine evaluates
sequentially, so this doesn't bite in practice).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from gepa.core.adapter import EvaluationBatch

from amem_gepa.datasets.locomo import LoCoMoInstance, LoCoMoQuestionGroup
from amem_gepa.gepa_stages import changed_components, frozen_violations
from amem_gepa.paper_repro import (
    _format_duration,
    _ollama_call_stats,
    _patch_ollama_chat,
    _ProgressTracker,
    _summarize_ollama_calls,
    ensure_nltk_data,
    ensure_repro_repo_importable,
)
from amem_gepa.repro_injection import (
    REQUIRED_PLACEHOLDERS,
    BuildTrace,
    LLMCallRecord,
    RecordingLLM,
    candidate_hash,
    injected_prompts,
    validate_candidate,
)

logger = logging.getLogger("amem_gepa.gepa_adapter")

DataInst = LoCoMoInstance | LoCoMoQuestionGroup

# Below this per-question score a question counts as a failure for
# reflective-dataset purposes. 0.5 rather than "any imperfection": token-F1
# in the 0.5-1.0 range is usually a phrasing gap the frozen QA prompt owns,
# not a memory-management failure worth reflecting on.
FAILURE_THRESHOLD = 0.5

# The exact option string test_advanced_robust.py's category-5 multiple
# choice offers alongside the trap answer.
REFUSAL_OPTION = "not mentioned in the conversation"

def reference_answer(q: LoCoMoInstance) -> str:
    """The string a prediction is scored against: the trap answer for
    adversarial questions (what the paper's own code does, docs/decisions/
    0013), the gold answer otherwise."""
    if q.is_adversarial:
        return str(q.adversarial_answer or "")
    return "" if q.gold_answer is None else str(q.gold_answer)


_HASH_DIR = re.compile(r"^[0-9a-f]{16}$")


def build_cache_signature(backend: str, model: str) -> str:
    """Path-safe name for the (backend, model) a memory was built with --
    the first component of every build-cache path. 'ollama' + 'qwen3.5:9b'
    -> 'ollama_qwen3.5-9b'; 'openai' + 'openai/gpt-4o-mini' ->
    'openai_openai-gpt-4o-mini'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{backend}_{model}").strip("-")


def legacy_cache_entries(cache_dir: Path) -> list[Path]:
    """Candidate-hash directories sitting directly under cache_dir: the
    layout used before builds were keyed by backend/model."""
    if not cache_dir.is_dir():
        return []
    return sorted(p for p in cache_dir.iterdir() if p.is_dir() and _HASH_DIR.match(p.name))


def migrate_legacy_cache(cache_dir: Path, backend: str, model: str) -> list[tuple[Path, Path]]:
    """Move every legacy cache_dir/<hash>/ into cache_dir/<signature>/<hash>/
    and stamp each build dir with a build_meta.json naming the backend/model
    the caller asserts built them. Refuses to overwrite: a hash that already
    exists under the signature is skipped and reported. Returns the
    (from, to) pairs that were moved."""
    target_root = cache_dir / build_cache_signature(backend, model)
    moved: list[tuple[Path, Path]] = []
    for src in legacy_cache_entries(cache_dir):
        dst = target_root / src.name
        if dst.exists():
            logger.warning("skipping %s: %s already exists", src, dst)
            continue
        target_root.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        for build_dir in sorted(p for p in dst.iterdir() if p.is_dir()):
            conv, _, turns = build_dir.name.rpartition("_t")
            meta = {
                "backend": backend,
                "model": model,
                "candidate_hash": src.name,
                "conversation_id": conv,
                "n_turns": int(turns) if turns.isdigit() else None,
                "created_at": None,
                "migrated_at": datetime.now().isoformat(timespec="seconds"),
            }
            (build_dir / "build_meta.json").write_text(json.dumps(meta, indent=2))
        moved.append((src, dst))
    return moved


# docs/decisions/0022 addendum -- task-model health guard. A broken GPU
# driver (nvidia-smi: "Driver/library version mismatch") made qwen3.5:9b
# answer "hello" with '//////...' until Ollama's repeat guard aborted it,
# while a GEPA run kept building memories from that output and caching
# them. The vendored controllers retry and then degrade silently, so
# nothing stopped. This canary runs the same tiny prompt the vendored
# connectivity check uses, before every fresh build / proxy re-noting and
# at the start of every evaluation, and on failure raises
# TaskModelUnhealthy AND drops gepa.stop into the run dir so the engine
# ends at the next boundary instead of looping on garbage.
HEALTH_PROMPT = "Reply with exactly one word: READY"


class TaskModelUnhealthy(RuntimeError):
    """The task model is returning garbage or nothing; refuse to build, score or cache."""


def looks_degenerate(text: str) -> bool:
    """Runaway output: one character or one short token dominating the reply."""
    s = (text or "").strip()
    if len(s) < 16:
        return False
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return max(counts.values()) / len(s) > 0.5


# Run-level counters persisted to `stats_path` after every evaluate() so a
# resumed run (same --run-label, docs/decisions/0017) reports totals for the
# whole run, not just the latest process.
_STATS_FIELDS = (
    "builds_performed",
    "build_cache_hits",
    "builds_resumed",
    "llm_calls",
    "questions_answered",
    "metric_calls",
    "evaluations",
    "build_seconds",
    "qa_seconds",
    "proxy_evaluations",
    "proxy_renotes",
)

# docs/decisions/0020: evaluation modes for a note_construction stage.
#   none         -- every candidate gets a full memory build (the default).
#   evidence     -- seed-built memory; re-construct only the notes that are
#                   evidence for the batch's questions with the candidate's
#                   note-construction prompt (tier A).
#   competitors  -- evidence notes plus the seed memory's top-k retrieval
#                   results for each question, the direct competitors (tier A+).
PROXY_MODES = ("none", "evidence", "competitors")
PROXY_COMPONENT = "note_construction"


@dataclass
class QuestionTrace:
    question: str
    category: int
    category_label: str
    prediction: str
    reference: str
    score: float
    evidence_turn_texts: list[str] = field(default_factory=list)
    evidence_retrieved: list[bool] = field(default_factory=list)
    raw_context: str = ""
    error: str | None = None


@dataclass
class ItemTrajectory:
    conversation_id: str
    questions: list[QuestionTrace] = field(default_factory=list)
    build_records: list = field(default_factory=list)  # list[LLMCallRecord]
    build_cache_hit: bool = False
    error: str | None = None
    validation_errors: list[str] = field(default_factory=list)
    # docs/decisions/0020: number of notes re-constructed on a seed-built
    # memory instead of a full build (0 = full build or cache hit).
    proxy_renoted: int = 0


class AMemGEPAAdapter:
    """GEPAAdapter[DataInst, ItemTrajectory, RolloutOutput] over the
    paper-repro pipeline. Train instances are LoCoMoQuestionGroups (one
    build amortized over ~15 stratified questions); val instances are
    individual LoCoMoInstances (per-instance Pareto granularity) -- both
    are grouped by conversation here, so a full-valset evaluation still
    costs one build per val conversation."""

    # GEPAAdapter's optional instruction-proposal hook. The library reads this
    # with plain attribute access (`adapter.propose_new_texts is not None`),
    # so it must exist: without it every reflection step died with
    # AttributeError and the first real smoke run burned its whole budget
    # re-evaluating the seed. None = use GEPA's default proposer, which calls
    # reflection_lm over make_reflective_dataset()'s output.
    propose_new_texts = None

    def __init__(
        self,
        backend: str,
        model: str,
        retrieve_k: int = 10,
        temperature_c5: float = 0.5,
        cache_dir: Path = Path("results/gepa_cache"),
        adversarial_scoring: str = "refusal",
        max_reflection_examples: int = 5,
        checkpoint_every_turns: int = 20,
        log_every: int = 10,
        max_metric_calls: int | None = None,
        stats_path: Path | None = None,
        ensure_nltk: bool = True,
        frozen_components: Mapping[str, str] | None = None,
        task_think: bool = False,
        seed_candidate: Mapping[str, str] | None = None,
        proxy_mode: str = "none",
        proxy_competitors_k: int = 10,
        health_check: bool = True,
    ):
        if adversarial_scoring not in ("refusal", "paper"):
            raise ValueError(f"adversarial_scoring must be 'refusal' or 'paper', got {adversarial_scoring!r}")
        if proxy_mode not in PROXY_MODES:
            raise ValueError(f"proxy_mode must be one of {PROXY_MODES}, got {proxy_mode!r}")
        self.seed_candidate = dict(seed_candidate) if seed_candidate else None
        self.proxy_mode = proxy_mode
        self.proxy_competitors_k = proxy_competitors_k
        self.health_check = bool(health_check)
        self.health_checks = 0
        self.health_failures = 0
        if proxy_mode != "none":
            # docs/decisions/0020: the surrogate re-notes on a memory built
            # with the SEED prompts, so it needs the seed, and it is only a
            # faithful surrogate when nothing but note_construction can
            # differ from that seed -- i.e. a 0019 stage with the other
            # three components frozen.
            if self.seed_candidate is None:
                raise ValueError("proxy_mode requires seed_candidate (the prompts the cached memory was built with)")
            expected_frozen = {c for c in self.seed_candidate if c != PROXY_COMPONENT}
            if set(frozen_components or {}) != expected_frozen:
                raise ValueError(
                    f"proxy_mode is only valid for a {PROXY_COMPONENT} stage: frozen_components must be "
                    f"exactly {sorted(expected_frozen)}, got {sorted(frozen_components or {})}"
                )
        self.backend = backend
        # docs/decisions/0019: in a single-component run, the other three
        # prompts must stay byte-identical to the seed. GEPA's FixedComponent
        # Selector already guarantees that for proposals; this is the
        # enforcement layer -- a candidate that differs on a frozen component
        # scores 0 without a build, like a template that fails validation.
        self.frozen_components = dict(frozen_components) if frozen_components else {}
        # Ollama thinking mode for the TASK model (memory building + QA),
        # docs/decisions/0016 default False, configurable via
        # `paper_repro.thinking` (docs/decisions/0021). Part of the build
        # cache key: the same prompts build a different memory with thinking
        # on, so the two must never share a cache entry.
        self.task_think = bool(task_think)
        self.model = model
        self.retrieve_k = retrieve_k
        self.temperature_c5 = temperature_c5
        self.cache_dir = Path(cache_dir)
        # Builds are keyed by (backend, model) as well as by candidate hash:
        # the same prompts build a different memory under a different task
        # model, and before this the key silently ignored that (the k-sweep
        # had the same bug, fixed in PR #7). Legacy entries written straight
        # under cache_dir/<hash>/ must be migrated with
        # scripts/migrate_gepa_cache.py (just migrate-gepa-cache).
        self.cache_signature = build_cache_signature(backend, model)
        self.build_cache_dir = self.cache_dir / self.cache_signature
        legacy = legacy_cache_entries(self.cache_dir)
        if legacy:
            logger.warning(
                "%d legacy build-cache entries found directly under %s (written before the cache was "
                "keyed by backend/model). They will NOT be used. If they were built with %s/%s, run: "
                "just migrate-gepa-cache %s %s --yes",
                len(legacy), self.cache_dir, backend, model, backend, model,
            )  # fmt: skip
        self.adversarial_scoring = adversarial_scoring
        self.max_reflection_examples = max_reflection_examples
        # docs/decisions/0017: an in-progress build checkpoints (memories +
        # retriever + LLM-call trace) every N turns so an interruption costs
        # at most N turns, not the whole conversation. 0 disables.
        self.checkpoint_every_turns = checkpoint_every_turns
        # Progress lines (count / avg latency / ETA) every N turns built or
        # questions answered.
        self.log_every = max(1, log_every)
        self.max_metric_calls = max_metric_calls
        self.stats_path = Path(stats_path) if stats_path else None
        # Run-level accounting (docs/decisions/0015: builds are the budget
        # currency; CLAUDE.md wants cost totals logged per run).
        self.builds_performed = 0
        self.build_cache_hits = 0
        self.builds_resumed = 0
        self.llm_calls = 0
        self.questions_answered = 0
        self.metric_calls = 0
        self.evaluations = 0
        self.build_seconds = 0.0
        self.qa_seconds = 0.0
        self.proxy_evaluations = 0
        self.proxy_renotes = 0
        # Wall-clock carried over from a previous process of the same run.
        self.prior_elapsed_seconds = 0.0
        self._started = time.monotonic()
        if self.stats_path is not None and self.stats_path.exists():
            self._load_stats()
        if ensure_nltk:
            # Same pre-flight `just reproduce` does (paper_repro.ensure_nltk_data):
            # the vendored utils.calculate_metrics calls nltk.word_tokenize,
            # which needs 'punkt_tab' at call time. Without this the first
            # real smoke run died with a LookupError on the very first scored
            # question -- *after* a full memory build. Done here, before any
            # build, so a missing resource fails in seconds instead.
            ensure_nltk_data()
        if backend == "ollama":
            # Same monkeypatch `just reproduce` installs (docs/decisions/0016):
            # forces `think=False` so a reasoning-capable local model
            # (qwen3.5:9b) doesn't spend ~100x the tokens per call here that
            # it was measured not to need there. Without this, the GEPA arm
            # and the baseline it is compared against would run the same
            # model under different generation settings.
            _patch_ollama_chat(think=self.task_think)

    # ------------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------------

    def evaluate(
        self,
        batch: list[DataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[ItemTrajectory, Any]:
        started = time.monotonic()
        before = (self.builds_performed, self.build_cache_hits, self.questions_answered)
        self._assert_task_model_healthy(candidate, where="evaluate")
        result = self._evaluate(batch, candidate, capture_traces)
        self.metric_calls += len(batch)
        self.evaluations += 1
        logger.info(
            "[eval #%d] %d items: %d builds, %d cache hits, %d questions in %s | %s",
            self.evaluations,
            len(batch),
            self.builds_performed - before[0],
            self.build_cache_hits - before[1],
            self.questions_answered - before[2],
            _format_duration(time.monotonic() - started),
            self.run_progress_line(),
        )
        self._save_stats()
        return result

    def _evaluate(
        self,
        batch: list[DataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[ItemTrajectory, Any]:
        problems = validate_candidate(candidate) + frozen_violations(candidate, self.frozen_components)
        if problems:
            # Never spend a build on a candidate that would crash at
            # .format() time (or that touched a frozen component) -- score 0
            # with the problems as the trace, so reflection can repair the
            # template instead of the run dying.
            logger.warning("Invalid candidate (%d problems), scoring 0: %s", len(problems), problems)
            trajectories = [
                ItemTrajectory(conversation_id=self._conv_id(item), validation_errors=problems) for item in batch
            ]
            return EvaluationBatch(
                outputs=["" for _ in batch],
                scores=[0.0 for _ in batch],
                trajectories=trajectories if capture_traces else None,
                num_metric_calls=len(batch),
            )

        cand_hash = candidate_hash(candidate)
        # Keyed by (conversation, turn count), not conversation alone: a
        # truncated smoke instance and a full instance of the same
        # conversation are different memory states and must not share a
        # build (or a cache entry -- see _cache_paths).
        agents: dict[tuple[str, int], tuple] = {}
        outputs: list[Any] = []
        scores: list[float] = []
        trajectories: list[ItemTrajectory] = []
        total_questions = sum(
            len(item.questions) if isinstance(item, LoCoMoQuestionGroup) else 1 for item in batch
        )
        # Every question this batch will ask of each conversation -- the
        # proxy (docs/decisions/0020) needs the whole set before it decides
        # which notes to re-construct, since one memory serves all of them.
        questions_by_key: dict[tuple[str, int], list[LoCoMoInstance]] = {}
        for item in batch:
            key = (self._conv_id(item), len(self._turns(item)))
            questions_by_key.setdefault(key, []).extend(
                item.questions if isinstance(item, LoCoMoQuestionGroup) else [item]
            )
        qa_tracker = _ProgressTracker(logger, f"[eval #{self.evaluations + 1}] QA", total_questions)

        for item in batch:
            conv_id = self._conv_id(item)
            turns = self._turns(item)
            agent_key = (conv_id, len(turns))
            if agent_key not in agents:
                agents[agent_key] = self._agent_for(
                    candidate, cand_hash, conv_id, turns, questions_by_key[agent_key]
                )
            agent, build_trace, cache_hit, build_error, renoted = agents[agent_key]

            traj = ItemTrajectory(
                conversation_id=conv_id,
                build_records=build_trace.records if build_trace else [],
                build_cache_hit=cache_hit,
                error=build_error,
                proxy_renoted=renoted,
            )
            questions = item.questions if isinstance(item, LoCoMoQuestionGroup) else [item]

            if build_error is not None:
                q_traces = [
                    QuestionTrace(
                        question=q.question,
                        category=q.category,
                        category_label=q.category_label,
                        prediction="",
                        reference=self._reference(q),
                        score=0.0,
                        error=f"memory build failed: {build_error}",
                    )
                    for q in questions
                ]
            else:
                q_traces = []
                for q in questions:
                    q_started = time.monotonic()
                    q_traces.append(self._answer_and_score(agent, q))
                    q_elapsed = time.monotonic() - q_started
                    qa_tracker.record(q_elapsed, cached=False)
                    self.qa_seconds += q_elapsed
                    self.questions_answered += 1
                    if qa_tracker.completed_units % self.log_every == 0 or (
                        qa_tracker.completed_units == total_questions
                    ):
                        logger.info(qa_tracker.progress_line(extra=f"conv={conv_id}"))

            traj.questions = q_traces
            item_scores = [qt.score for qt in q_traces]
            score = sum(item_scores) / len(item_scores) if item_scores else 0.0
            prediction_out = (
                [qt.prediction for qt in q_traces]
                if isinstance(item, LoCoMoQuestionGroup)
                else q_traces[0].prediction
            )
            outputs.append(prediction_out)
            scores.append(score)
            trajectories.append(traj)

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
            num_metric_calls=len(batch),
        )

    # ------------------------------------------------------------------
    # build / cache
    # ------------------------------------------------------------------

    def _conv_id(self, item: DataInst) -> str:
        return item.conversation_id

    def _turns(self, item: DataInst) -> list:
        return item.turns

    def _cache_paths(self, cand_hash: str, conv_id: str, n_turns: int) -> dict[str, Path]:
        # n_turns in the path keeps truncated smoke builds (docs/decisions/
        # 0015's smoke addendum) from colliding with full builds of the
        # same conversation under the same candidate.
        # Under the backend/model signature dir (PR #16); a thinking-on task
        # model (docs/decisions/0021) gets its own candidate dir on top.
        cand_dir = f"{cand_hash}-think" if self.task_think else cand_hash
        base = self.build_cache_dir / cand_dir / f"{conv_id}_t{n_turns}"
        return {
            "dir": base,
            "memories": base / "memories.pkl",
            "retriever": base / "retriever.pkl",
            "retriever_embeddings": base / "retriever_embeddings.npy",
            "trace": base / "build_trace.json",
            "meta": base / "build_meta.json",
        }

    def _build_meta(self, cand_hash: str, conv_id: str, n_turns: int) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "candidate_hash": cand_hash,
            "conversation_id": conv_id,
            "n_turns": n_turns,
            "task_thinking": self.task_think,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

    def _cache_entry_matches(self, paths: dict[str, Path]) -> bool:
        """A build written (or migrated) with a build_meta.json must have been
        made by this backend/model; anything else is treated as a miss. An
        entry without meta predates the meta file but already sits under
        this signature's directory, so it is accepted."""
        if not paths["meta"].exists():
            return True
        try:
            meta = json.loads(paths["meta"].read_text())
        except Exception as e:  # noqa: BLE001
            logger.warning("unreadable %s (%s) -- treating the entry as a miss", paths["meta"], e)
            return False
        if meta.get("backend") != self.backend or meta.get("model") != self.model:
            logger.warning(
                "cache entry %s was built by %s/%s, not %s/%s -- ignoring it",
                paths["dir"], meta.get("backend"), meta.get("model"), self.backend, self.model,
            )  # fmt: skip
            return False
        # Entries written before docs/decisions/0021 carry no task_thinking key;
        # they were all built with thinking off (ADR 0016).
        if bool(meta.get("task_thinking", False)) != self.task_think:
            logger.warning(
                "cache entry %s was built with task thinking %s, not %s -- ignoring it",
                paths["dir"], meta.get("task_thinking", False), self.task_think,
            )  # fmt: skip
            return False
        return True

    def _make_agent(self, candidate: dict[str, str]):
        ensure_repro_repo_importable()
        from test_advanced_robust import RobustAdvancedMemAgent

        agent = RobustAdvancedMemAgent(self.model, self.backend, self.retrieve_k, self.temperature_c5)
        # Wrap both controllers (memory building + QA answering go through
        # memory_system's; query-keyword generation goes through
        # retriever_llm's) so every call is counted and classifiable.
        agent.memory_system.llm_controller.llm = RecordingLLM(agent.memory_system.llm_controller.llm, candidate)
        agent.retriever_llm.llm = RecordingLLM(agent.retriever_llm.llm, candidate)
        return agent

    def _build_or_load(self, candidate: dict[str, str], cand_hash: str, conv_id: str, turns: list) -> tuple:
        """Returns (agent, BuildTrace|None, cache_hit, error|None). The
        BuildTrace is persisted at build time regardless of capture_traces:
        a later capture_traces=True evaluation of the same (candidate,
        conversation) hits the cache and would otherwise have no
        construction/evolution trace to reflect over -- rebuilding just to
        re-record would cost a full build."""
        paths = self._cache_paths(cand_hash, conv_id, len(turns))
        try:
            agent = self._make_agent(candidate)
        except Exception as e:  # noqa: BLE001 -- backend down, submodule missing, ...
            logger.error("[%s] agent construction failed: %s", conv_id, e)
            return None, None, False, str(e)

        if paths["memories"].exists() and self._cache_entry_matches(paths):
            try:
                with open(paths["memories"], "rb") as f:
                    cached_memories = pickle.load(f)
                agent.memory_system.memories = cached_memories
                if paths["retriever"].exists():
                    agent.memory_system.retriever = agent.memory_system.retriever.load(
                        str(paths["retriever"]), str(paths["retriever_embeddings"])
                    )
                else:
                    agent.memory_system.retriever = agent.memory_system.retriever.load_from_local_memory(
                        cached_memories, "all-MiniLM-L6-v2"
                    )
                build_trace = (
                    BuildTrace.from_json(paths["trace"].read_text()) if paths["trace"].exists() else None
                )
                self.build_cache_hits += 1
                logger.info("[%s] cache hit for candidate %s (%d memories)", conv_id, cand_hash, len(cached_memories))
                return agent, build_trace, True, None
            except Exception as e:  # noqa: BLE001
                logger.warning("[%s] cache load failed (%s) -- rebuilding", conv_id, e)

        # About to spend a build and cache its result: make sure the model is
        # producing sane output first (a cached garbage build poisons every
        # later evaluation of this candidate, docs/decisions/0022 addendum).
        self._assert_task_model_healthy(candidate, where=f"build {conv_id}", agent=agent)

        build_trace = BuildTrace(conversation_id=conv_id, candidate_hash=cand_hash)
        partial = self._partial_paths(paths["dir"])
        start_turn = 0
        if partial["state"].exists():
            restored = self._restore_partial(agent, partial, conv_id, len(turns))
            if restored is not None:
                start_turn, prior_records = restored
                # Pre-interruption construction/evolution calls stay in the
                # trace, so reflection over this build still sees them.
                agent.memory_system.llm_controller.llm.records = list(prior_records)
                self.builds_resumed += 1
        records_before = len(agent.memory_system.llm_controller.llm.records)

        tracker = _ProgressTracker(
            logger, f"[build {conv_id} cand={cand_hash[:8]}] memory-build", len(turns)
        )
        for _ in range(start_turn):
            tracker.record(0.0, cached=True)
        build_started = time.monotonic()
        try:
            with injected_prompts(candidate):
                for idx in range(start_turn, len(turns)):
                    turn = turns[idx]
                    # Exact content format from test_advanced_robust.py's
                    # evaluate_dataset (including the missing space) -- the
                    # baseline numbers were produced with it, so the GEPA
                    # arm must match.
                    content = "Speaker " + turn.speaker + "says : " + turn.text
                    _ollama_call_stats.clear()
                    turn_started = time.monotonic()
                    agent.add_memory(content, time=turn.date_time)
                    elapsed = time.monotonic() - turn_started
                    tracker.record(elapsed, cached=False)
                    done = idx + 1
                    ollama_summary = _summarize_ollama_calls(list(_ollama_call_stats))
                    if tracker.is_outlier(elapsed):
                        logger.warning(
                            "[%s] slow memory-build turn %d: %.1fs (running avg %.1fs)%s",
                            conv_id,
                            done,
                            elapsed,
                            tracker.avg_latency,
                            f" -- {ollama_summary}" if ollama_summary else "",
                        )
                    if done % self.log_every == 0 or done == len(turns):
                        logger.info(tracker.progress_line(extra=ollama_summary))
                    checkpoint_due = (
                        self.checkpoint_every_turns
                        and done < len(turns)
                        and done % self.checkpoint_every_turns == 0
                    )
                    if checkpoint_due:
                        self._write_partial(agent, partial, conv_id, done)
        except Exception as e:  # noqa: BLE001
            logger.error(
                "[%s] memory build failed at turn %d/%d: %s",
                conv_id,
                tracker.completed_units,
                len(turns),
                e,
            )
            return None, None, False, str(e)

        build_trace.records = list(agent.memory_system.llm_controller.llm.records)
        self.builds_performed += 1
        self.build_seconds += time.monotonic() - build_started
        self.llm_calls += len(build_trace.records) - records_before

        try:
            paths["dir"].mkdir(parents=True, exist_ok=True)
            with open(paths["memories"], "wb") as f:
                pickle.dump(agent.memory_system.memories, f)
            agent.memory_system.retriever.save(str(paths["retriever"]), str(paths["retriever_embeddings"]))
            paths["trace"].write_text(build_trace.to_json())
            paths["meta"].write_text(json.dumps(self._build_meta(cand_hash, conv_id, len(turns)), indent=2))
            self._discard_partial(partial)
        except Exception as e:  # noqa: BLE001
            # A failed cache write must not fail the evaluation -- the
            # in-memory agent is still valid, we just pay the build again
            # next time.
            logger.warning("[%s] cache write failed: %s", conv_id, e)

        return agent, build_trace, False, None

    # ------------------------------------------------------------------
    # task-model health guard (docs/decisions/0022 addendum)
    # ------------------------------------------------------------------

    def _assert_task_model_healthy(self, candidate: dict[str, str], where: str, agent=None) -> None:
        if not self.health_check:
            return
        self.health_checks += 1
        if agent is None:
            try:
                agent = self._make_agent(candidate)
            except Exception as e:  # noqa: BLE001
                self._emergency_stop(f"could not construct the task-model controller for a health check: {e}")
        llm = agent.memory_system.llm_controller.llm
        inner = getattr(llm, "_inner", llm)  # bypass RecordingLLM: the canary is not part of any trace
        try:
            reply = inner.get_completion(HEALTH_PROMPT, temperature=0.0)
        except Exception as e:  # noqa: BLE001
            self._emergency_stop(f"health check at {where}: the call failed: {e}")
        text = (reply or "").strip()
        if looks_degenerate(text):
            self._emergency_stop(f"health check at {where}: degenerate reply {text[:60]!r}")
        if "ready" not in text.lower():
            self._emergency_stop(f"health check at {where}: expected READY, got {text[:60]!r}")

    def _emergency_stop(self, reason: str) -> None:
        """Log, drop gepa.stop next to the run's stats file so GEPA ends at the
        next iteration boundary, and raise so nothing from this evaluation is
        scored or cached."""
        self.health_failures += 1
        logger.error(
            "TASK MODEL UNHEALTHY -- %s. Stopping the run; check the Ollama host (nvidia-smi, "
            "`ollama run <model> hello`) before resuming.",
            reason,
        )
        if self.stats_path is not None:
            try:
                stop = self.stats_path.parent / "gepa.stop"
                stop.parent.mkdir(parents=True, exist_ok=True)
                stop.write_text(f"task model unhealthy: {reason}\n")
            except OSError as e:
                logger.warning("could not write gepa.stop: %s", e)
        raise TaskModelUnhealthy(reason)

    # ------------------------------------------------------------------
    # mid-build checkpoints (docs/decisions/0017)
    # ------------------------------------------------------------------

    @staticmethod
    def _partial_paths(build_dir: Path) -> dict[str, Path]:
        base = build_dir / "partial"
        return {
            "dir": base,
            "state": base / "state.pkl",
            "retriever": base / "retriever.pkl",
            "retriever_embeddings": base / "retriever_embeddings.npy",
        }

    def _write_partial(
        self, agent, partial: dict[str, Path], conv_id: str, turns_done: int
    ) -> None:
        """Snapshot an in-progress build. The memories, the turn count and
        the LLM-call records go in ONE pickle so they can't disagree with
        each other; the retriever is saved via the vendored code's own
        save() (same file format as the final cache) so the resumed build
        continues with exactly the retriever state it had, rather than one
        re-derived from the notes (which load_from_local_memory would
        build with a different document format). Every file is written to
        a temp name and os.replace()d, so a crash mid-write leaves the
        previous checkpoint intact; a crash between the replaces leaves a
        retriever/memories count mismatch that _restore_partial detects
        and discards."""
        try:
            partial["dir"].mkdir(parents=True, exist_ok=True)
            state = {
                "turns_done": turns_done,
                "evo_cnt": getattr(agent.memory_system, "evo_cnt", None),
                "memories": agent.memory_system.memories,
                "records": [r.to_dict() for r in agent.memory_system.llm_controller.llm.records],
            }
            tmp_state = partial["state"].with_suffix(".tmp")
            with open(tmp_state, "wb") as f:
                pickle.dump(state, f)
            tmp_retriever = partial["retriever"].with_suffix(".tmp")
            tmp_embeddings = partial["retriever_embeddings"].with_suffix(".tmp.npy")
            agent.memory_system.retriever.save(str(tmp_retriever), str(tmp_embeddings))
            os.replace(tmp_state, partial["state"])
            os.replace(tmp_retriever, partial["retriever"])
            if tmp_embeddings.exists():
                os.replace(tmp_embeddings, partial["retriever_embeddings"])
            logger.info("[%s] build checkpoint written at turn %d", conv_id, turns_done)
        except Exception as e:  # noqa: BLE001 -- a failed checkpoint must not fail the build
            logger.warning("[%s] build checkpoint at turn %d failed: %s", conv_id, turns_done, e)

    def _restore_partial(self, agent, partial: dict[str, Path], conv_id: str, n_turns: int):
        """Returns (turns_done, prior LLMCallRecords) after loading the
        checkpoint into `agent`, or None (with the checkpoint discarded) if
        it is unusable -- in which case the build simply starts over."""
        try:
            with open(partial["state"], "rb") as f:
                state = pickle.load(f)
            turns_done = int(state["turns_done"])
            memories = state["memories"]
            if not 0 < turns_done < n_turns:
                raise ValueError(f"turns_done={turns_done} is not inside (0, {n_turns})")
            retriever = agent.memory_system.retriever.load(
                str(partial["retriever"]), str(partial["retriever_embeddings"])
            )
            corpus = getattr(retriever, "corpus", None)
            if corpus is not None and len(corpus) != len(memories):
                raise ValueError(
                    f"retriever has {len(corpus)} documents but {len(memories)} memories"
                )
            agent.memory_system.memories = memories
            agent.memory_system.retriever = retriever
            if state.get("evo_cnt") is not None and hasattr(agent.memory_system, "evo_cnt"):
                agent.memory_system.evo_cnt = state["evo_cnt"]
            records = [LLMCallRecord(**r) for r in state.get("records", [])]
            logger.info(
                "[%s] resuming interrupted build at turn %d/%d (%d memories, %d LLM calls)",
                conv_id,
                turns_done,
                n_turns,
                len(memories),
                len(records),
            )
            return turns_done, records
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "[%s] build checkpoint unusable (%s) -- rebuilding from scratch", conv_id, e
            )
            self._discard_partial(partial)
            return None

    @staticmethod
    def _discard_partial(partial: dict[str, Path]) -> None:
        for key in ("state", "retriever", "retriever_embeddings"):
            try:
                partial[key].unlink(missing_ok=True)
            except OSError:
                pass
        try:
            partial["dir"].rmdir()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # run-level progress + persisted accounting (docs/decisions/0017)
    # ------------------------------------------------------------------

    @property
    def elapsed_seconds(self) -> float:
        return self.prior_elapsed_seconds + (time.monotonic() - self._started)

    def eta_seconds(self) -> float | None:
        """Rough remaining wall-clock from the metric-call budget at the
        run's average pace so far. Honest about what it is: GEPA's cache-
        hit rate and acceptance rate change over a run, so this swings --
        it answers "days or hours?", not "when exactly?"."""
        if not self.max_metric_calls or self.metric_calls <= 0:
            return None
        remaining = max(self.max_metric_calls - self.metric_calls, 0)
        return self.elapsed_seconds / self.metric_calls * remaining

    def run_progress_line(self) -> str:
        bits = [f"run: builds={self.builds_performed}", f"cache_hits={self.build_cache_hits}"]
        if self.builds_resumed:
            bits.append(f"resumed_builds={self.builds_resumed}")
        if self.builds_performed:
            bits.append(f"avg_build={_format_duration(self.build_seconds / self.builds_performed)}")
        bits.append(f"questions={self.questions_answered}")
        if self.questions_answered:
            bits.append(f"avg_qa={self.qa_seconds / self.questions_answered:.1f}s")
        bits.append(f"llm_calls={self.llm_calls}")
        if self.proxy_evaluations:
            bits.append(f"proxy_evals={self.proxy_evaluations}")
            bits.append(f"renoted={self.proxy_renotes}")
        if self.max_metric_calls:
            bits.append(f"metric_calls={self.metric_calls}/{self.max_metric_calls}")
            eta = self.eta_seconds()
            if eta is not None:
                bits.append(f"ETA~{_format_duration(eta)} (rough, at current pace)")
        else:
            bits.append(f"metric_calls={self.metric_calls}")
        bits.append(f"elapsed={_format_duration(self.elapsed_seconds)}")
        return " | ".join(bits)

    def stats(self) -> dict:
        data = {field_name: getattr(self, field_name) for field_name in _STATS_FIELDS}
        data["elapsed_seconds"] = self.elapsed_seconds
        return data

    def _save_stats(self) -> None:
        if self.stats_path is None:
            return
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.stats(), indent=2))
            os.replace(tmp, self.stats_path)
        except Exception as e:  # noqa: BLE001
            logger.warning("could not write run stats to %s: %s", self.stats_path, e)

    def _load_stats(self) -> None:
        try:
            data = json.loads(self.stats_path.read_text())
            for field_name in _STATS_FIELDS:
                current = getattr(self, field_name)
                setattr(self, field_name, type(current)(data.get(field_name, current)))
            self.prior_elapsed_seconds = float(data.get("elapsed_seconds", 0.0))
            logger.info(
                "resuming run accounting from %s: %s", self.stats_path, self.run_progress_line()
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "could not read run stats from %s (%s) -- counting from zero", self.stats_path, e
            )

    # ------------------------------------------------------------------
    # answering + scoring
    # ------------------------------------------------------------------

    def _reference(self, q: LoCoMoInstance) -> str:
        return reference_answer(q)

    def build_for_conversation(self, candidate: dict[str, str], conv_id: str, turns: list) -> tuple:
        """Public entry point for tools other than GEPA's engine (the held-out
        test evaluation, docs/decisions/0018) that need a memory built with a
        candidate's prompts and want the same cache / checkpoint / tracing
        behaviour as training. Returns (agent, BuildTrace|None, cache_hit,
        error|None). Raises on an invalid candidate rather than scoring 0:
        a human invoked this deliberately, so fail loudly."""
        problems = validate_candidate(candidate) + frozen_violations(candidate, self.frozen_components)
        if problems:
            raise ValueError(f"invalid candidate: {problems}")
        return self._build_or_load(candidate, candidate_hash(candidate), conv_id, turns)

    def agent_for_questions(
        self, candidate: dict[str, str], conv_id: str, turns: list, questions: list[LoCoMoInstance]
    ) -> tuple:
        """Like build_for_conversation, but honours proxy_mode (docs/decisions/
        0020) when the candidate qualifies. Returns (agent, BuildTrace|None,
        cache_hit, error|None, notes_re-constructed)."""
        problems = validate_candidate(candidate) + frozen_violations(candidate, self.frozen_components)
        if problems:
            raise ValueError(f"invalid candidate: {problems}")
        return self._agent_for(candidate, candidate_hash(candidate), conv_id, turns, questions)

    # ------------------------------------------------------------------
    # proxy evaluation for a note_construction stage (docs/decisions/0020)
    # ------------------------------------------------------------------

    def _proxy_applies(self, candidate: dict[str, str]) -> bool:
        """The surrogate is used only when the candidate differs from the
        seed in note_construction and nothing else. The seed itself takes
        the normal path (a cache hit), so its proxy score IS its full-build
        score, which keeps the two scales anchored at the baseline."""
        if self.proxy_mode == "none" or self.seed_candidate is None:
            return False
        changed = changed_components(candidate, self.seed_candidate)
        return changed == [PROXY_COMPONENT]

    def _agent_for(
        self, candidate: dict[str, str], cand_hash: str, conv_id: str, turns: list, questions: list
    ) -> tuple:
        if self._proxy_applies(candidate):
            return self._proxy_agent(candidate, cand_hash, conv_id, turns, questions)
        agent, trace, cache_hit, error = self._build_or_load(candidate, cand_hash, conv_id, turns)
        return agent, trace, cache_hit, error, 0

    def _proxy_agent(
        self, candidate: dict[str, str], cand_hash: str, conv_id: str, turns: list, questions: list
    ) -> tuple:
        """Seed-built memory + the candidate's note-construction prompt applied
        only to the notes that matter for `questions`. See docs/decisions/0020
        for what this captures (the evidence notes' own retrievability) and
        what it deliberately does not (distractor competition beyond the
        sampled competitors, evolution inputs, consolidation timing)."""
        seed_hash = candidate_hash(self.seed_candidate)
        seed_paths = self._cache_paths(seed_hash, conv_id, len(turns))
        # Same backend/model/thinking check the normal cache path applies
        # (build_meta.json, ADRs 0016/0021): a seed build made under other
        # settings is a miss, and _build_or_load rebuilds and re-stamps it.
        if not seed_paths["memories"].exists() or not self._cache_entry_matches(seed_paths):
            # One-time: the seed build is the thing every proxy evaluation of
            # this conversation reuses. Built through the normal path so it is
            # cached (and checkpointed) exactly like any other build.
            logger.info("[%s] proxy: no cached seed build -- building it once", conv_id)
            _agent, _trace, _hit, seed_error = self._build_or_load(
                self.seed_candidate, seed_hash, conv_id, turns
            )
            if seed_error is not None:
                return None, None, False, f"seed build failed: {seed_error}", 0

        # A fresh agent wrapped for the CANDIDATE (so RecordingLLM classifies
        # the re-noting calls under the candidate's template prefix), loaded
        # with the seed's memory. Each load deserializes fresh objects, so
        # mutating them never touches the cached seed on disk.
        try:
            agent = self._make_agent(candidate)
            with open(seed_paths["memories"], "rb") as f:
                memories = pickle.load(f)
            agent.memory_system.memories = memories
            if seed_paths["retriever"].exists():
                agent.memory_system.retriever = agent.memory_system.retriever.load(
                    str(seed_paths["retriever"]), str(seed_paths["retriever_embeddings"])
                )
            else:
                agent.memory_system.retriever = agent.memory_system.retriever.load_from_local_memory(
                    memories, "all-MiniLM-L6-v2"
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("[%s] proxy: could not load the seed build (%s) -- full build instead", conv_id, e)
            agent, trace, cache_hit, error = self._build_or_load(candidate, cand_hash, conv_id, turns)
            return agent, trace, cache_hit, error, 0

        notes = list(agent.memory_system.memories.values())
        if len(notes) != len(turns):
            # The turn->note mapping the proxy relies on does not hold (a
            # truncated or partial build under this key?); be correct, not fast.
            logger.warning(
                "[%s] proxy: seed build has %d notes for %d turns -- full build instead",
                conv_id, len(notes), len(turns),
            )  # fmt: skip
            agent, trace, cache_hit, error = self._build_or_load(candidate, cand_hash, conv_id, turns)
            return agent, trace, cache_hit, error, 0

        self._assert_task_model_healthy(candidate, where=f"proxy {conv_id}", agent=agent)
        evidence_idx, competitor_idx = self._select_renote_indices(agent, turns, questions)
        selected = sorted(evidence_idx | competitor_idx)
        recorder = agent.memory_system.llm_controller.llm
        records_before = len(recorder.records)
        started = time.monotonic()
        try:
            with injected_prompts(candidate):
                for idx in selected:
                    self._renote(agent, idx, turns[idx])
        except Exception as e:  # noqa: BLE001
            logger.error("[%s] proxy: re-noting failed: %s", conv_id, e)
            return None, None, False, f"proxy re-noting failed: {e}", 0

        new_records = list(recorder.records[records_before:])
        trace = BuildTrace(conversation_id=conv_id, candidate_hash=cand_hash, records=new_records)
        self.proxy_evaluations += 1
        self.proxy_renotes += len(selected)
        self.llm_calls += len(new_records)
        logger.info(
            "[%s] proxy(%s): re-noted %d of %d notes (%d evidence, %d competitors) with candidate %s "
            "in %s, %d LLM calls",
            conv_id, self.proxy_mode, len(selected), len(notes), len(evidence_idx),
            len(competitor_idx - evidence_idx), cand_hash[:8],
            _format_duration(time.monotonic() - started), len(new_records),
        )  # fmt: skip
        return agent, trace, True, None, len(selected)

    def _select_renote_indices(self, agent, turns: list, questions: list) -> tuple[set[int], set[int]]:
        """Note indices to re-construct. Evidence: LoCoMo's per-question
        evidence dia_ids mapped through turn order (note i == turn i).
        Competitors (mode 'competitors'): the seed memory's top-k retrieval
        for the question text -- the notes the evidence has to out-rank.
        The question text, not an LLM keyword query, keeps this free of LLM
        calls; it is a sampling heuristic for channel (b) in 0020, not a
        reproduction of answer-time retrieval."""
        by_dia = {t.dia_id: i for i, t in enumerate(turns)}
        evidence: set[int] = set()
        competitors: set[int] = set()
        for q in questions:
            for dia in q.evidence or []:
                if dia in by_dia:
                    evidence.add(by_dia[dia])
            if self.proxy_mode == "competitors" and agent.memory_system.memories:
                try:
                    hits = agent.memory_system.retriever.search(q.question, self.proxy_competitors_k)
                except Exception as e:  # noqa: BLE001
                    logger.warning("proxy: competitor lookup failed (%s) -- evidence only for this question", e)
                    hits = []
                competitors.update(int(i) for i in hits if 0 <= int(i) < len(turns))
        return evidence, competitors

    def _renote(self, agent, idx: int, turn) -> None:
        """Re-run note construction for one stored note under the currently
        injected prompts and re-embed its retriever row. Mirrors what
        add_note did for it originally (RobustMemoryNote.analyze_content ->
        keywords/context/tags; retriever document from those fields); links
        and every other note are left as the seed built them."""
        ensure_repro_repo_importable()
        from memory_layer_robust import RobustMemoryNote

        content = "Speaker " + turn.speaker + "says : " + turn.text
        analysis = RobustMemoryNote.analyze_content(content, agent.memory_system.llm_controller)
        note = list(agent.memory_system.memories.values())[idx]
        note.keywords = analysis.get("keywords") or []
        context = analysis.get("context") or "General"
        note.context = " ".join(context) if isinstance(context, list) else context
        note.tags = analysis.get("tags") or []
        self._reembed(agent.memory_system.retriever, idx, note)

    @staticmethod
    def _reembed(retriever, idx: int, note) -> None:
        """Replace retriever row `idx` with the re-noted document, in whichever
        of the vendored code's two document formats that row currently uses
        (add_documents' 'content: ... context: ...' form, or the
        'content , metadata' form consolidate_memories rebuilds with)."""
        old_doc = retriever.corpus[idx]
        if old_doc.startswith("content:"):
            new_doc = (
                "content:" + note.content + " context:" + note.context
                + " keywords: " + ", ".join(note.keywords) + " tags: " + ", ".join(note.tags)
            )  # fmt: skip
        else:
            metadata = f"{note.context} {' '.join(note.keywords)} {' '.join(note.tags)}"
            new_doc = note.content + " , " + metadata
        retriever.corpus[idx] = new_doc
        retriever.embeddings[idx] = retriever.model.encode([new_doc])[0]
        ids = getattr(retriever, "document_ids", None)
        if isinstance(ids, dict):
            if ids.get(old_doc) == idx:
                ids.pop(old_doc, None)
            ids[new_doc] = idx

    def _score(self, prediction: str, q: LoCoMoInstance, reference: str) -> float:
        ensure_repro_repo_importable()
        from utils import calculate_metrics

        if q.is_adversarial:
            if self.adversarial_scoring == "refusal":
                # The paper's stated intent for category 5 ("assess models'
                # ability to identify unanswerable queries"): correct
                # behavior is picking the refusal option, not the trap
                # (docs/decisions/0015; the sign ambiguity in the paper's
                # own scoring is documented in 0013 and left open there).
                return 1.0 if REFUSAL_OPTION in prediction.lower() else 0.0
            # "paper" mode: their calculate_metrics against the trap text,
            # exactly as their aggregation does it -- kept selectable for
            # investigating the sign ambiguity, not the training default.
            return float(calculate_metrics(prediction, reference)["f1"]) if reference else 0.0

        if not reference:
            return 0.0
        return float(calculate_metrics(prediction, reference)["f1"])

    def _answer_and_score(self, agent, q: LoCoMoInstance) -> QuestionTrace:
        ensure_repro_repo_importable()
        from llm_text_parsers import parse_plain_text_answer

        reference = self._reference(q)
        qa_llm_calls_before = len(agent.memory_system.llm_controller.llm.records) + len(
            agent.retriever_llm.llm.records
        )
        try:
            raw_prediction, _user_prompt, raw_context = agent.answer_question(q.question, q.category, reference)
            prediction = parse_plain_text_answer(raw_prediction)
            error = None
        except Exception as e:  # noqa: BLE001
            prediction, raw_context, error = "", "", str(e)
        self.llm_calls += (
            len(agent.memory_system.llm_controller.llm.records)
            + len(agent.retriever_llm.llm.records)
            - qa_llm_calls_before
        )

        score = 0.0 if error else self._score(prediction, q, reference)

        evidence_texts = self._evidence_turn_texts(q)
        evidence_retrieved = [self._text_in_context(t, raw_context) for t in evidence_texts]

        return QuestionTrace(
            question=q.question,
            category=q.category,
            category_label=q.category_label,
            prediction=prediction,
            reference=reference,
            score=score,
            evidence_turn_texts=evidence_texts,
            evidence_retrieved=evidence_retrieved,
            raw_context=raw_context[:4000],
            error=error,
        )

    @staticmethod
    def _evidence_turn_texts(q: LoCoMoInstance) -> list[str]:
        if not q.evidence:
            return []
        by_dia = {t.dia_id: t.text for t in q.turns}
        return [by_dia[d] for d in q.evidence if d in by_dia]

    @staticmethod
    def _text_in_context(turn_text: str, context: str) -> bool:
        """Whether an evidence turn made it into the retrieved context.
        Substring on a normalized slice rather than equality: the context
        embeds turn text inside 'memory content: Speaker Xsays : ...' lines."""
        needle = " ".join(turn_text.split()).lower()[:80]
        return bool(needle) and needle in " ".join(context.split()).lower()

    # ------------------------------------------------------------------
    # make_reflective_dataset
    # ------------------------------------------------------------------

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[ItemTrajectory, Any],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        trajectories = eval_batch.trajectories or []

        # A candidate that failed placeholder validation never ran -- the
        # only useful reflection is "fix the template".
        validation_errors = next((t.validation_errors for t in trajectories if t.validation_errors), None)
        if validation_errors:
            return {
                component: [
                    {
                        "Inputs": {"current_prompt_template": candidate.get(component, "")},
                        "Generated Outputs": "(not executed -- template invalid)",
                        "Feedback": "The candidate is invalid and scored 0 without running: "
                        + "; ".join(validation_errors)
                        + ". "
                        + self._placeholder_constraint(component),
                    }
                ]
                for component in components_to_update
            }

        dataset: dict[str, list[dict[str, Any]]] = {}
        for component in components_to_update:
            if component == "note_construction":
                examples = self._note_construction_examples(trajectories)
            else:
                examples = self._evolution_examples(component, trajectories)
            if not examples:
                examples = [self._aggregate_example(component, trajectories)]
            for ex in examples:
                ex["Feedback"] += " " + self._placeholder_constraint(component)
            dataset[component] = examples[: self.max_reflection_examples]
        return dataset

    @staticmethod
    def _placeholder_constraint(component: str) -> str:
        required = sorted("{" + f + "}" for f in REQUIRED_PLACEHOLDERS.get(component, frozenset()))
        return (
            f"CONSTRAINT: the rewritten prompt is a Python str.format template and must contain exactly "
            f"these placeholders: {', '.join(required)} -- no other placeholders, and any literal brace "
            "must be doubled ('{{' / '}}'). It must also keep an explicitly parseable output format, since "
            "the response is consumed by a fixed plain-text parser."
        )

    def _failed_and_passed(self, trajectories: list[ItemTrajectory]) -> tuple[list, list]:
        failed, passed = [], []
        for traj in trajectories:
            for qt in traj.questions:
                (failed if qt.score < FAILURE_THRESHOLD else passed).append((traj, qt))
        return failed, passed

    @staticmethod
    def _find_records(traj: ItemTrajectory, kind: str, containing: str | None = None) -> list:
        needle = " ".join(containing.split()).lower()[:60] if containing else None
        out = []
        for record in traj.build_records:
            if record.kind != kind:
                continue
            if needle and needle not in " ".join(record.prompt.split()).lower():
                continue
            out.append(record)
        return out

    def _note_construction_examples(self, trajectories: list[ItemTrajectory]) -> list[dict[str, Any]]:
        """Failures attributed to note construction: the note's content IS
        the raw turn (the pipeline stores it verbatim), so what this prompt
        controls is *retrievability* -- keywords/context/tags are embedded
        alongside the content and are what similarity search actually
        matches on. A failed question whose evidence turn never showed up
        in the retrieved context points here."""
        examples: list[dict[str, Any]] = []
        failed, _ = self._failed_and_passed(trajectories)
        for traj, qt in failed:
            for turn_text, retrieved in zip(qt.evidence_turn_texts, qt.evidence_retrieved):
                records = self._find_records(traj, "note_construction", containing=turn_text)
                if not records:
                    continue
                if retrieved:
                    feedback = (
                        f"The evidence turn WAS retrieved into the QA context, yet the final answer "
                        f"was wrong (predicted {qt.prediction!r}, gold {qt.reference!r}, "
                        f"score {qt.score:.2f}). The extracted context/keywords may be diluting or "
                        "misrepresenting what the turn actually establishes."
                    )
                else:
                    feedback = (
                        f"A later {qt.category_label} question ({qt.question!r}, gold {qt.reference!r}) "
                        f"FAILED (predicted {qt.prediction!r}, score {qt.score:.2f}) and this evidence "
                        "turn was NOT among the retrieved memories. The keywords/context/tags produced "
                        "below are what retrieval embeds and matches against -- they did not surface "
                        "this turn for that question. Dates/times, entities, and relations the question "
                        "hinges on need to be recoverable from them."
                    )
                examples.append(
                    {
                        "Inputs": {
                            "turn_content (the {content} input)": turn_text,
                            "question_later_asked": qt.question,
                        },
                        "Generated Outputs": records[0].response,
                        "Feedback": feedback,
                    }
                )
                if len(examples) >= self.max_reflection_examples:
                    return examples
        return examples

    def _evolution_examples(self, component: str, trajectories: list[ItemTrajectory]) -> list[dict[str, Any]]:
        """Failures attributed to the evolution steps: links decide
        neighborhood expansion during retrieval (find_related_memories_raw
        follows note.links), and neighbor context/tag rewrites change what
        later retrieval embeds. An evolution call that touched a failed
        question's evidence turn is the most attributable example we can
        offer; failing that, any calls of this component paired with
        aggregate failure context."""
        examples: list[dict[str, Any]] = []
        failed, _ = self._failed_and_passed(trajectories)
        for traj, qt in failed:
            for turn_text, retrieved in zip(qt.evidence_turn_texts, qt.evidence_retrieved):
                for record in self._find_records(traj, component, containing=turn_text):
                    status = "was retrieved but the answer was still wrong" if retrieved else (
                        "was NOT among the retrieved memories for that question"
                    )
                    examples.append(
                        {
                            "Inputs": {"formatted_prompt_excerpt": record.prompt[:2500]},
                            "Generated Outputs": record.response,
                            "Feedback": (
                                f"This evolution step processed a turn that a later {qt.category_label} "
                                f"question depended on ({qt.question!r}, gold {qt.reference!r}); the "
                                f"evidence {status}, and the question scored {qt.score:.2f} "
                                f"(predicted {qt.prediction!r}). Links created here drive neighborhood "
                                "expansion at retrieval time, and tag/context updates change what "
                                "retrieval embeds -- this decision did not make the memory reachable "
                                "when it mattered."
                            ),
                        }
                    )
                    if len(examples) >= self.max_reflection_examples:
                        return examples
        return examples

    def _aggregate_example(self, component: str, trajectories: list[ItemTrajectory]) -> dict[str, Any]:
        """Fallback when no per-call attribution was possible (e.g. the
        component never fired on an evidence turn, or traces came back
        empty): one aggregate example so GEPA's proposer always has
        something concrete, per-category scores included so scarce
        categories stay visible (docs/decisions/0004)."""
        all_q = [qt for traj in trajectories for qt in traj.questions]
        by_cat: dict[str, list[float]] = {}
        for qt in all_q:
            by_cat.setdefault(qt.category_label, []).append(qt.score)
        cat_summary = ", ".join(
            f"{label}: {sum(scores) / len(scores):.2f} (n={len(scores)})" for label, scores in sorted(by_cat.items())
        )
        worst = sorted(all_q, key=lambda qt: qt.score)[:3]
        worst_summary = "; ".join(
            f"{qt.category_label} {qt.question!r} -> predicted {qt.prediction!r}, gold {qt.reference!r}"
            for qt in worst
        )
        fired = sum(len(self._find_records(traj, component)) for traj in trajectories)
        return {
            "Inputs": {"note": f"aggregate rollout summary ({len(all_q)} questions)"},
            "Generated Outputs": f"this component produced {fired} LLM calls in the traced builds",
            "Feedback": (
                f"No single call could be attributed to a specific failure. Mean score per category: "
                f"{cat_summary}. Worst questions: {worst_summary}. Consider whether this prompt's "
                "decisions (what to extract/link/update) preserve the information those questions needed."
            ),
        }

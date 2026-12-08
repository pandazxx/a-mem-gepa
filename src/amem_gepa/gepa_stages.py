"""Sequential single-prompt GEPA training (docs/decisions/0019).

The first full GEPA run (docs/experiments/004) let GEPA's default round-robin
selector rewrite a different one of the four memory prompts each iteration,
so the accepted candidates mixed changes to all four and the +5.6 validation
gain did not survive on the test split. This module supports the alternative:
optimize ONE component per run while the other three stay byte-identical to
that run's seed candidate -- coordinate ascent over the four prompts, one
stage per prompt, the next stage seeded from the previous stage's winner.

Three pieces, all small:

- FixedComponentSelector: a gepa ReflectionComponentSelector that always
  names the same component. gepa builds a child as `parent.copy()` with only
  the selected components' texts replaced (gepa/proposer/reflective_mutation/
  reflective_mutation.py), and merge proposals are off in our runs, so this
  alone guarantees the frozen components never change.
- frozen_violations(): the belt-and-braces check the adapter applies to every
  candidate it is asked to evaluate -- a candidate that differs from the seed
  on a frozen component scores 0 without spending a build, exactly like a
  template that fails placeholder validation (repro_injection).
- load_seed_candidate(): a seed directory plus per-component file overrides,
  so stage N+1 can start from stage N's committed
  `src/amem_gepa/prompts/<component>.v<N>.txt` (CLAUDE.md's prompt-versioning
  rule) rather than from a gitignored results/ directory.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from amem_gepa.repro_injection import COMPONENTS, load_baseline_candidate

# The order the stages run in. note_construction first: it is the upstream
# step (every evolution prompt consumes its keywords/context, and its output
# is what retrieval embeds), it fires on every turn, and its reflection
# dossier is the most directly attributable one (an evidence turn that was
# never retrieved points at the note written for it). The three evolution
# prompts follow in pipeline order. docs/decisions/0019 has the reasoning.
COMPONENT_ORDER: tuple[str, ...] = (
    "note_construction",
    "evolution_decision",
    "evolution_strengthen",
    "evolution_update_neighbors",
)
assert set(COMPONENT_ORDER) == set(COMPONENTS)


def _check_component(component: str) -> None:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component {component!r}; expected one of {list(COMPONENTS)}")


class FixedComponentSelector:
    """gepa `ReflectionComponentSelector` (a Protocol, duck-typed) that
    ignores the round-robin bookkeeping in GEPAState and always selects the
    one component this run is optimizing."""

    def __init__(self, component: str):
        _check_component(component)
        self.component = component

    def __call__(self, state, trajectories, subsample_scores, candidate_idx, candidate) -> list[str]:
        return [self.component]

    def __repr__(self) -> str:
        return f"FixedComponentSelector({self.component!r})"


def frozen_components(seed: Mapping[str, str], component: str) -> dict[str, str]:
    """The seed's texts for every component except `component` -- what the
    adapter holds every evaluated candidate to."""
    _check_component(component)
    return {name: seed[name] for name in COMPONENTS if name != component}


def frozen_violations(candidate: Mapping[str, str], frozen: Mapping[str, str]) -> list[str]:
    """Human/LLM-readable problems, empty if every frozen component is
    byte-identical to its frozen text. Same shape as
    repro_injection.validate_candidate's output so the adapter can treat the
    two identically."""
    free = sorted(set(COMPONENTS) - set(frozen))
    problems = []
    for name in COMPONENTS:
        if name in frozen and candidate.get(name) != frozen[name]:
            problems.append(
                f"{name}: this component is FROZEN for this run and must stay byte-identical to the "
                f"seed candidate; only {', '.join(free) or 'nothing'} may change (docs/decisions/0019)"
            )
    return problems


def changed_components(candidate: Mapping[str, str], seed: Mapping[str, str]) -> list[str]:
    return [name for name in COMPONENTS if candidate.get(name) != seed.get(name)]


def parse_seed_override(spec: str) -> tuple[str, Path]:
    """`component=path/to/prompt.txt` -> (component, Path). Raises ValueError
    on a malformed spec or an unknown component."""
    if "=" not in spec:
        raise ValueError(f"seed override must look like component=path, got {spec!r}")
    component, path = spec.split("=", 1)
    component = component.strip()
    _check_component(component)
    if not path.strip():
        raise ValueError(f"seed override for {component} has an empty path")
    return component, Path(path.strip())


def load_seed_candidate(seed_dir: Path, overrides: Mapping[str, Path] | None = None) -> dict[str, str]:
    """The four prompt files under `seed_dir` (baseline_repro/ by default,
    or a previous stage's best_candidate/), with individual components
    replaced by the files in `overrides` -- how a stage picks up the
    previous stage's committed winner (prompts/<component>.v<N>.txt)."""
    candidate = load_baseline_candidate(Path(seed_dir))
    for component, path in (overrides or {}).items():
        _check_component(component)
        candidate[component] = Path(path).read_text()
    return candidate


# ---------------------------------------------------------------------------
# Training-signal noise control (docs/decisions/0022)
# ---------------------------------------------------------------------------


class AllElementsImproveAcceptance:
    """gepa AcceptanceCriterion (duck-typed `should_accept(proposal, state)`):
    accept a child only if it beats its parent on EVERY minibatch element,
    not merely on the sum. With 2-group minibatches the default sum rule let
    children through on one lucky group (experiments/004: 3 of 13 accepted
    candidates were below the seed on full validation); requiring both
    groups to improve is a stricter gate at zero extra cost."""

    def should_accept(self, proposal, state) -> bool:
        before = list(proposal.subsample_scores_before or [])
        after = list(proposal.subsample_scores_after or [])
        if not before or len(before) != len(after):
            return False
        return all(a > b for a, b in zip(after, before, strict=True))


ACCEPTANCE_CRITERIA = {
    "sum": "strict_improvement",  # gepa's default: sum(after) > sum(before)
    "all": AllElementsImproveAcceptance,
}


def make_acceptance(name: str):
    """'sum' -> gepa's built-in string, 'all' -> AllElementsImproveAcceptance()."""
    try:
        value = ACCEPTANCE_CRITERIA[name]
    except KeyError as e:
        raise ValueError(f"acceptance must be one of {sorted(ACCEPTANCE_CRITERIA)}, got {name!r}") from e
    return value() if isinstance(value, type) else value


def rescore_candidates(
    adapter,
    candidates: list[dict[str, str]],
    gepa_scores: list[float],
    valset: list,
    top_k: int = 3,
) -> list[dict]:
    """Fresh re-evaluation of the seed and the top-k candidates by GEPA's
    validation aggregate, on the same valset, through adapter.evaluate().

    Why: GEPA's reported best score is the maximum of several noisy
    evaluations and is biased upward (the winner's curse -- experiments/008:
    the same memory scored 0.3798 as a selected winner and 0.3309 as a fresh
    seed). A fresh pass gives every candidate one unbiased draw, and the
    seed's fresh score is the only fair baseline for the winner's. Cheap:
    accepted candidates' validation builds are cached, so this is QA only.

    Returns rows sorted by fresh score, each {idx, gepa_score, fresh_score,
    delta_vs_fresh_seed}; the seed (idx 0) is always included.
    """
    order = sorted(range(len(candidates)), key=lambda i: gepa_scores[i], reverse=True)
    chosen = [0] + [i for i in order if i != 0][: max(0, top_k)]
    fresh: dict[int, float] = {}
    for idx in chosen:
        batch = adapter.evaluate(valset, candidates[idx])
        fresh[idx] = sum(batch.scores) / len(batch.scores) if batch.scores else 0.0
    seed_fresh = fresh[0]
    rows = [
        {
            "idx": idx,
            "gepa_score": float(gepa_scores[idx]),
            "fresh_score": float(fresh[idx]),
            "delta_vs_fresh_seed": float(fresh[idx] - seed_fresh),
        }
        for idx in chosen
    ]
    rows.sort(key=lambda r: r["fresh_score"], reverse=True)
    return rows


def format_rescore(rows: list[dict]) -> str:
    lines = ["| candidate | GEPA val (max of noisy draws) | fresh val | vs fresh seed |", "|---|---|---|---|"]
    for r in rows:
        tag = " (seed)" if r["idx"] == 0 else ""
        lines.append(
            f"| {r['idx']}{tag} | {r['gepa_score']:.4f} | {r['fresh_score']:.4f} | {r['delta_vs_fresh_seed']:+.4f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Wall-clock / iteration caps for build-bound stages (docs/decisions/0022,
# addendum). GEPA's budget is metric calls; for a full-build stage the real
# cost is builds per iteration, and a strict acceptance rule means the
# metric-call budget is spent almost entirely on minibatch iterations, each
# of which builds `minibatch` conversations. 800 calls with nothing accepted
# is ~330 iterations x 2 builds x ~1 h.
# ---------------------------------------------------------------------------


class MaxIterationsStopper:
    """gepa StopperProtocol: stop once GEPA has run `max_iterations`
    iterations (state.i counts them, resumes included)."""

    def __init__(self, max_iterations: int):
        self.max_iterations = int(max_iterations)

    def __call__(self, gepa_state) -> bool:
        return int(getattr(gepa_state, "i", 0)) >= self.max_iterations


def worst_case_builds(max_metric_calls: int, valset_size: int, minibatch: int) -> int:
    """Builds a stage can cost if NO candidate is ever accepted: every metric
    call after the seed's validation pass is a minibatch element, and each
    element is one (child) build. Parent-side builds are cache hits after
    the first iteration, so this is the child-side count."""
    remaining = max(0, int(max_metric_calls) - int(valset_size))
    return remaining  # one build per minibatch element

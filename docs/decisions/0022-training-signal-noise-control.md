# 0022: Control answer-sampling noise in the training signal — deterministic QA, every-group acceptance, fresh run-end re-score

## Status

Accepted (2026-11-30). Changes how training and validation rollouts are
*scored*; changes nothing about how memory is built or how the held-out
test comparison ([0018](0018-held-out-test-comparison.md)) is run.

## Context

Three runs measured the same thing from different angles:

- [experiments/005](../experiments/005-gepa-stage1-note-construction-qwen3.5-9b.md)
  and [006](../experiments/006-gepa-stage2-evolution-decision-qwen3.5-9b.md):
  the identical cached memory, re-answered in a later run, moved 1.3–1.8
  points of overall F1 on 596 test questions and 5.4 points of adversarial
  refusal rate.
- [0020](0020-proxy-evaluation-for-note-construction.md)'s calibration: the
  identical baseline memory answered three times on 464 validation
  questions scored 0.2874 / 0.2773 / 0.2859 overall; open-domain (n=18)
  0.132 / 0.077 / 0.141.
- [experiments/008](../experiments/008-gepa-stage3-note-construction-proxy-qwen3.5-9b.md):
  v1's memory scored **0.3798** when stage 1 selected it as the best of six
  candidates and **0.3309** when re-answered as a fresh seed -- the winner's
  curse, 4.9 points on the 138-question training subset.

The source is the QA-time calls: the vendored pipeline answers at
temperature 0.7 (temperature_c5 = 0.5 for adversarial) and generates the
retrieval keywords at the controller default, also 0.7. Every rollout
re-samples both. The consequences for GEPA, which selects on exactly these
numbers, are:

1. **Acceptance is a coin flip on noise.** A 2-group minibatch is ~30
   questions; the default rule accepts if the *sum* improves, so one lucky
   group carries a child through. In 004, 3 of 13 accepted candidates were
   below the seed on full validation.
2. **The reported best is biased upward.** `best_val_aggregate` is the
   maximum over all candidates' single noisy evaluations. Every headline
   number so far (004: 0.3784, 005: 0.3798, 006: 0.3668, 008: 0.3782)
   overstates its candidate by an unknown amount; the comparison against
   the seed's *first* draw is not fair either, since the seed had no chance
   to be lucky.
3. **Validation gains do not transfer.** 004: +5.6 on validation, -2.3 on
   test under the same objective. 008: +4.7 surrogate, -1.2 full-build.

## Decision

Three changes, all in how rollouts are scored, none in what is built:

- **Deterministic QA for training and validation rollouts.** The adapter
  takes `qa_temperature` (config `gepa.qa_temperature`, default **0.0**;
  CLI `--qa-temperature`, `-1` for the paper's). It is applied through
  `RecordingLLM.temperature_override` on both of the agent's wrappers
  *after* a memory is built, loaded, or proxy-re-noted, so the keyword
  query and the answer call use it while note construction and evolution
  never do. Builds are cached and shared with the test comparison; they
  stay paper-faithful. **The held-out test comparison keeps the paper's
  temperatures**: `gepa-test-eval` refuses `--qa-temperature` on the test
  split and defaults to the paper's elsewhere. Ollama at temperature 0 is
  near-deterministic rather than bit-exact (no seed is pinned); the point
  is to remove most of the variance, not all of it.
- **Every-group acceptance for single-component stages.**
  `AllElementsImproveAcceptance` (gepa's `acceptance_criterion` hook): a
  child is accepted only if it beats its parent on every minibatch group.
  Config `gepa_single_component.acceptance: all` (default for
  `--component` stages; `sum` restores gepa's default; CLI `--acceptance`).
  With `--proxy`, a 4-group minibatch (`--minibatch 4`) is affordable and
  recommended on top of it; the default minibatch stays 2 because
  full-build stages pay one build per group.
- **Fresh re-score at run end.** After `gepa.optimize` returns, the seed and
  the top-k candidates by GEPA's aggregate (config `gepa.rescore_top_k`,
  default 3) are each evaluated once more on the validation set through
  the same adapter (same proxy mode, same QA temperature). The table is
  printed, saved as `rescore.json`, and included in `summary.json`; the
  fresh winner is saved as `best_fresh_candidate/` next to GEPA's
  `best_candidate/`. The fresh seed score is the fair baseline. Cheap:
  accepted candidates' validation builds are cached, so this is QA only
  (~10 min per candidate on the 138-question subset at ~5 s/question, less
  with the proxy).

### Addendum (2026-12-04): the metric-call budget is the wrong unit for build-bound stages

The first stage run under this ADR (evolution_decision, full builds,
`--minibatch 4`, `acceptance: all`) ran for days. Cause, not a slowdown: a
stricter acceptance rule means fewer accepted candidates, so fewer of the
800 metric calls go to (cheap, cached) validation passes and nearly all go
to minibatch iterations -- and in a full-build stage every minibatch
element is a fresh child build (~1 h on the local 9B model). 800 calls
with nothing accepted is ~660 child builds; minibatch 4 just means 4 of
them per iteration. The proxy stage (008) never saw this because its
"builds" were minutes.

Decision: `--max-hours` (gepa `TimeoutStopCondition`) and
`--max-iterations` (`MaxIterationsStopper`) on `run_gepa_optimize`, both
graceful (the run-end re-score and summary still happen); the run plan
prints the worst-case build count for full-build stages and warns when no
cap is set. Recommendation for full-build stages: keep `--minibatch 2`
(the earlier suggestion of 4 for the evolution stage was wrong -- 4 is for
proxy stages) and set `--max-hours` to the time you are actually willing
to spend; a run that hits the cap is a complete run, resumable later with
the same label and a higher cap. The metric-call budget remains the
safety ceiling, not the plan.

## Consequences

- Validation numbers from runs before and after this ADR are not
  comparable (different QA temperature). Within-run paired comparisons
  remain the only valid statistic, as 006 already concluded.
- Deterministic answering removes *answer* noise, not *memory* noise: a
  candidate's build is still one sample of a stochastic construction
  process (the build calls keep their temperatures). What is left is the
  variance GEPA is actually supposed to optimize.
- The training objective's adversarial reading (refusal) is more
  sensitive to temperature than the others (temperature_c5 was tuned at
  0.5 by the paper's authors for the multiple-choice format). A
  deterministic model may refuse systematically more or less; the
  fresh-seed baseline absorbs the level shift, and the test comparison is
  unaffected.
- `rescore_top_k` adds (k+1) validation passes to every run. On a 138-
  question subset that is under an hour even without the proxy; set it to
  0 for smoke runs via `gepa_smoke` if it ever matters.
- The first run under this ADR should report, in its experiment doc, the
  fresh-seed vs GEPA-seed gap (expected to be near zero now) as the direct
  check that the noise is gone.

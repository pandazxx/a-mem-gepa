# 0023: Design review after experiments 004–008 — what "divide and conquer" bought, what it did not, and the way forward

## Status

**Proposed** (2026-12-06). A retrospective with options, not a new mechanism.
The decisions it recommends are listed at the end; each needs its own
go-ahead (and, where it changes the method, its own ADR).

## The question that prompted this

> I thought the idea of the proxy was divide and conquer: it only touches
> and trains note construction and leaves the rest untouched. Why does an
> evolution stage still take full builds, for days?

The intent is right and is what [0019](0019-sequential-single-prompt-training.md)
and [0020](0020-proxy-evaluation-for-note-construction.md) implement. The
gap is between *which prompt is being changed* and *which work has to be
redone to score the change*. Those are the same thing for note
construction and different things for the three evolution prompts. This
ADR traces how we got here, states the cost model honestly, and lays out
the options.

## Decision trail

| ADR | decided | assumed | what the runs showed |
|---|---|---|---|
| [0014](0014-gepa-targets-repro-pipeline.md) | optimize the repro pipeline's 4 prompts jointly, round-robin | the 4 prompts interact, so optimize together | 004: +5.6 val → -2.3 test. Winner changed 2 of 4 prompts; the gain was one strengthen rewrite that also pushed the model to fall for traps |
| [0015](0015-gepa-training-method.md) | builds are the budget currency; whole-conversation rollouts; 5/2/3 split; refusal direction for category 5 | ~45 min/build; metric-call budget ≈ builds | ~89 min/build on the local 9B model; 96% of 6.3 days was building. The metric-call budget is *not* proportional to builds once acceptance gets strict ([0022 addendum](0022-training-signal-noise-control.md)) |
| [0019](0019-sequential-single-prompt-training.md) | one prompt per run, others frozen, stages chained, gate on held-out | attribution per prompt; a stage per week acceptable | 005: note construction, single-hop +6.3 (CI clear), overall +1.9 (straddles), kept. 006: evolution decision, +3.6 paper metric but refusal -8.5, **a wash under the training objective**, discarded. Gating on the test split leaks selection into the only held-out data |
| [0020](0020-proxy-evaluation-for-note-construction.md) | for a note-construction stage, reuse the seed build and re-note only question-relevant cards | note construction's effect is per-card; evolution's is relational | calibrated on v1 (competitors tier matches the full build's sign in every category); 008: a stage in 3.6 h; its winner null vs v1 under full builds |
| [0022](0022-training-signal-noise-control.md) | deterministic QA for training rollouts; every-group acceptance; fresh run-end re-score | answer noise dominates selection | same memory re-answered: ±1–2 points overall, 4.9 points on the 138-question subset (winner's curse). Strict acceptance + 4-group rounds in a full-build stage → days (addendum) |

Three threads run through this:

1. **Noise, not search, has been the binding constraint.** Every
   "validation gain" to date was within one or two noise widths; two of
   three held-out checks reversed or washed out. 0022 fixes the answer
   half; build noise (prompts run at temperature 0.7 inside the build)
   remains.
2. **The cost model was build-bound from day one and the budget unit never
   was.** 0015 said so and then set the budget in metric calls anyway.
3. **"Divide and conquer" divides *what is optimized* cleanly but divides
   *what is recomputed* only for note construction.** That is the gap the
   question points at.

## Why evolution stages need full builds — the dependency, stated once

Per message, the pipeline does: write the card (sheet 1, one call, uses
only this message) → find the 5 nearest existing cards → decide (sheet 2)
→ link (sheet 3) / rewrite neighbours (sheet 4). Sheets 2–4 take the
*current drawer* as input, and their outputs (links, rewritten
neighbours, and therefore the embeddings of old cards) change the drawer
that the next message sees. A candidate sheet 2 at message *k* changes
which cards are neighbours at message *k+1*, what sheet 3 links there,
what sheet 4 rewrites, and so on to the end. There is no per-card surgery
that reproduces that, because the cards a question depends on were shaped
by cards unrelated to the question. Sheet 1 has no such dependency: a card
is written from its own message, which is exactly why 0020 works for it.

So in an evolution stage the frozen note-construction sheet is "left
untouched" in the sense that matters for *attribution* — but its calls are
still *re-executed* in every build, and so are the frozen sheets 3 and 4
with inputs that differ from the seed's after the first divergence. The
proxy is a shortcut for scoring sheet 1; it was never a general "only
rerun the trained sheet" mechanism, and the ADRs did not claim it was.
This review exists because the summary language ("one prompt at a time")
invited that reading.

## What a full-build stage actually costs now

From 004/005/008: 1,630–1,870 LLM calls per build (~300 turns × 1 note
call + 1–3 evolution calls + retries); 42–89 min per build on `qwen3.5:9b`
depending on conversation length. Per iteration: `minibatch` child builds
(parent side cached after first use). Per accepted candidate: 2 validation
builds. Budget 800 metric calls, strict acceptance, minibatch 4 → up to
~165 iterations × 4 builds (0022 addendum). Minibatch 2 with a 36 h cap →
~20–40 iterations, comparable to 006.

## Options

### A. Keep the structure, fix the cost model (cheap, mostly done)

- Time/iteration caps (`--max-hours`, `--max-iterations`, PR #18). **Done.**
- Minibatch 2 for full-build stages; 4 only with the proxy. **Documented.**
- Run the pending evolution-decision stage this way: ~1.5 days, a result
  comparable to 006 but with the noise fixes.

### B. Make full-build stages cheaper without changing what they measure

- **B1. Parallel builds within one evaluation.** The groups in a
  minibatch, and the 2 validation conversations, are independent builds of
  the *same* candidate. The adapter builds them sequentially; the prompt
  injection is module-global, so different candidates cannot run
  concurrently, but the same candidate on different conversations can.
  With Ollama serving concurrent requests (`OLLAMA_NUM_PARALLEL`) and the
  V100's headroom, wall-clock per iteration drops toward one build time
  instead of `minibatch` build times. Expected 1.5–3×; needs a measurement
  on the actual server before relying on it. Engineering only, no method
  change.
- **B2. Response cache for frozen-sheet calls.** In an evolution stage,
  sheet 1 is frozen and its prompt for a given message is byte-identical
  across candidates, so its (sampled, temperature 0.7) response from the
  seed build can be replayed instead of regenerated. Saves the
  note-construction share of build calls, roughly 15–35% (the retry
  fallback is part of that share). Sheets 3/4 are frozen too but their
  prompts embed neighbour text that diverges from the seed's once the
  candidate's decisions differ, so their hit rate decays through the
  conversation. Keyed by (model, prompt text, temperature); never applied
  to the trained component. Cheap to build on the existing `RecordingLLM`
  wrapper. This is the generalisation of the question's intuition: *reuse
  the untouched sheets' outputs* — it just buys less than hoped because
  most of a build's calls are evolution calls.
- **B3. Prefix builds for training groups.** Build only up to the last
  evidence turn any question in the group needs. Exact (the chain is
  replayed, just stopped early); saves whatever fraction of the
  conversation lies after the group's last evidence turn, typically
  20–30%. 0015 deferred the cruder "truncated conversations" variant for
  biasing toward sparse memory; this variant has no such bias because the
  questions still see everything they depend on. Validation stays full.

B1 and B3 compose; B2 composes with both. Together, an evolution stage at
minibatch 2 plausibly drops from ~1.5 days to well under a day.

### C. Fix the signal further (method changes, each needs an ADR)

- **C1. Deterministic builds for the GEPA study.** 0022 made answering
  deterministic; builds still run sheets at 0.7. Two builds of the same
  candidate differ, which is noise GEPA cannot optimize away. Building at
  temperature 0 (for the study only; the paper reproduction keeps its
  temperatures and its own cache signature) would make each candidate's
  memory a single deterministic object. Cost: a new cache signature
  component (`qa_temperature` is already part of a run's identity; build
  temperature would join backend/model/thinking), and the baseline must be
  rebuilt the same way for a like-for-like comparison. This is the largest
  remaining noise source and the cheapest to remove.
- **C2. Gate stages on validation, not test.** Already flagged on #11;
  005 and 006 both used the test split for the keep/discard decision.
  Either rotate the split or require a gain on both validation
  conversations. The test split should be touched once, at the end.
- **C3. Two objectives, not one.** 006's lesson: the evolution prompts
  trade factual recall against refusals, and a single aggregate hides it.
  GEPA 0.1.4 supports per-objective scores (`objective_scores`,
  `frontier_type="objective"`/`"hybrid"`); the adapter does not use them.
  Reporting {factual F1, refusal rate} as two objectives and accepting only
  children that regress neither would encode the proposal's criterion 2
  into the search instead of discovering violations at the gate.

### D. Reconsider the target (strategic)

Two passes over note construction found a small, real-looking single-hop
gain and then nothing; one pass over evolution decision found a recall-
for-refusal trade. With a 9B task model and a 138-question validation set,
the honest prior is that the remaining headroom per prompt is a few
points at most, below the noise floor until C1 lands. The highest-value
next step is therefore not another stage but **the noise fixes plus one
clean re-run of the evolution-decision stage with two objectives**; if
that is also null, the study's answer for this model is "the paper's
prompts are near a local optimum for a 9B backbone", which is a
publishable negative result and should be written as such.

## Recommendation

1. Merge #18 (caps, deterministic QA, re-score). Run nothing new until it
   is in.
2. Implement B1 (parallel same-candidate builds) and B3 (prefix builds)
   — one PR, engineering only, measured on the real server; B2 if B1's
   measurement disappoints.
3. ADR + implementation for C1 (deterministic builds, new cache
   signature) and C3 (two objectives). C2 is a one-paragraph policy ADR.
4. Then rerun the evolution-decision stage: minibatch 2, 36 h cap, two
   objectives, validation-gated. Compare with 006.
5. Write up the result either way; if null, write the negative result.

What is explicitly *not* recommended: another note-construction pass
(saturated for this model), a larger budget before the noise fixes, or
widening minibatches in full-build stages.

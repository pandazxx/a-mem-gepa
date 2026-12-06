# 008: Note construction again, seeded from v1, trained with the proxy — qwen3.5:9b

- Date: training 2026-11-29 (3.6 h wall-clock); full-build validation
  re-score 2026-11-29 → 2026-11-30 (2.8 h)
- Config: `configs/base.yaml` with the `gepa_single_component` overrides;
  code at the merge of PRs #11, #13, #15, #16 on `main`
- GEPA budget: `max_metric_calls=800` (actual 880), `reflection_minibatch_size=2`,
  task model `ollama/qwen3.5:9b` (thinking off), reflection model
  `ollama/qwen3.5:9b` via LiteLLM, `retrieve_k=10`,
  `adversarial_scoring=refusal`
- Component optimized: **`note_construction`** (second time; frozen:
  the paper's three evolution prompts, `frozen_intact: true`)
- Seed: the paper's prompts with `note_construction` replaced by
  `prompts/note_construction.v1.txt` (stage 1's winner,
  [005](005-gepa-stage1-note-construction-qwen3.5-9b.md))
- **Evaluation mode: `--proxy competitors`**
  ([ADR 0020](../decisions/0020-proxy-evaluation-for-note-construction.md)) —
  the first training run on the surrogate
- Command: `just gepa-optimize-component note_construction --seed-file note_construction=src/amem_gepa/prompts/note_construction.v1.txt --proxy competitors --yes`
  (run label `gepa_note_construction_20261129_063643`, not resumed)

## What changed vs. the previous experiment

Two things at once, deliberately: a second pass over note construction
(stage 2's evolution-decision winner was discarded in [006](006-gepa-stage2-evolution-decision-qwen3.5-9b.md),
so v1 + the paper's evolution prompts remained the best accepted stack),
and the first use of the proxy, calibrated in ADR 0020 against v1 itself.
Same models, budget, validation subset and objective as 005/006, so the
run-level numbers are comparable to those.

## Results

### Training (surrogate scores — the 138-question subset, training objective)

| | val aggregate |
|---|---|
| seed = v1, **as re-scored at the start of this run** (cached memory, re-answered) | **0.3309** |
| best candidate (surrogate, max over 6 candidates) | 0.3782 |
| apparent gain, surrogate | +4.7 |

6 candidates after 13 iterations (5 accepted, 38%; stage 1 was 5 of 14).
Every candidate differs from the seed in `note_construction` only.

**The seed line is the most informative number in this run.** v1's memory
here is byte-identical to the memory that scored **0.3798** when stage 1
selected it (cache hit on the same build), yet re-answered fresh it scored
**0.3309** — 4.9 points lower. [006](006-gepa-stage2-evolution-decision-qwen3.5-9b.md)
had already inferred v1 re-scored below 0.3668 as stage 2's seed. Three
draws of the same memory:

| v1 scored as | validation aggregate |
|---|---|
| stage 1's selected winner (max over 6 candidates) | 0.3798 |
| stage 2's seed | < 0.3668 |
| this run's seed | 0.3309 |
| paper's prompts, 004/005 seed, for reference | 0.3221 |

This is the **winner's curse**: GEPA reports the best of several noisy
scores, and the best of several noisy draws is biased upward. v1's real
validation edge over the paper's prompts is on the order of 1–3 points, not
the 5.8 that 005's headline implied — consistent with its held-out result
there (+1.9 overall, interval straddling zero). The same bias sits on this
run's 0.3782.

### Full-build validation re-score: this run's winner vs v1

`just gepa-test-eval results/gepa_note_construction_20261129_063643/best_candidate --split val --baseline-dir results/candidates/note_v1 --yes`
— both arms full builds (v1's cached, the winner's 2 fresh), all 464
validation questions, paper metric suite, paired bootstrap, 10,000
resamples. "baseline" = v1 stack, "candidate" = this run's winner.

| category | n | baseline F1 | candidate F1 | delta F1 [95% CI] | baseline BLEU-1 | candidate BLEU-1 |
|---|---|---|---|---|---|---|
| multi_hop | 69 | 0.2701 | 0.2493 | -0.0208 [-0.0669, +0.0277] | 0.2121 | 0.1998 |
| temporal | 72 | 0.3433 | 0.3399 | -0.0034 [-0.0728, +0.0642] | 0.2962 | 0.2775 |
| open_domain | 18 | 0.0218 | 0.0924 | +0.0706 [-0.0022, +0.1935] | 0.0151 | 0.0758 |
| single_hop | 198 | 0.4073 | 0.3835 | -0.0238 [-0.0676, +0.0197] | 0.3568 | 0.3359 |
| adversarial | 107 | 0.3435 | 0.3375 | -0.0060 [-0.0974, +0.0858] | 0.3295 | 0.3122 |
| overall | 464 | 0.3473 | 0.3349 | **-0.0124 [-0.0436, +0.0188]** | 0.3063 | 0.2911 |

Adversarial, refusal reading: baseline 0.6822, candidate 0.7290, delta
+0.0467 [-0.0467, +0.1308].

Under the training objective (refusal rate in place of adversarial F1,
weighted by n): baseline **0.4254**, candidate **0.4252** — identical.
Under the paper's metrics the winner is 1.2 points *worse* overall, interval
including zero; the only positive row is open-domain on 18 questions.

**Decision: not adopted.** v1 remains the note-construction prompt. The
winner is kept on record as `prompts/note_construction.run008-proxy.txt`
(not a `vN`: version numbers are for accepted stage winners).

### Second calibration point for the proxy (ADR 0020)

| comparison | surrogate said | full build says |
|---|---|---|
| ADR 0020 calibration: v1 vs paper's prompts (candidate handed to the proxy) | +0.059 [+0.028, +0.091] | +0.048 [+0.015, +0.081] |
| this run: winner vs v1 (candidate *selected by* the proxy) | +4.7 on the 138-subset, in-run | -1.2 [-4.4, +1.9] on all 464 |

The two rows are not the same measurement (138-question training objective
with winner's-curse bias vs 464-question paper metrics, fresh), so this is
not a clean proxy failure. What can be said: the proxy's ranking signal in
this run was not strong enough to pick a candidate that beats its seed
under full builds, and nothing in the surrogate numbers warned of that.
Whether the proxy's channel-(b) blind spot or plain answer noise dominates
cannot be separated from one run. ADR 0020's status is updated with this
point; the policy it already required — full-build re-score before
committing — is what caught it.

## Pareto front summary

6 candidates, 13 iterations, 5 accepted (`docs/experiments/008/run_log.json`,
`candidates.json`). Every candidate differs from the seed in
`note_construction` only. Surrogate validation aggregates from
`gepa_state.bin` (138-question subset, training objective):

| candidate | parent | accepted at iteration | surrogate val aggregate | vs seed |
|---|---|---|---|---|
| 0 (seed = v1) | -- | -- | **0.3309** | -- |
| **1 (GEPA's best)** | 0 | 1 | **0.3782** | +4.7 |
| 2 | 0 | 4 | 0.3596 | +2.9 |
| 3 | 1 | 5 | 0.3371 | +0.6 |
| 4 | 2 | 7 | 0.3357 | +0.5 |
| 5 | 0 | 12 | 0.3678 | +3.7 |

The winner is the **very first proposal** (iteration 1, a direct child of
the seed); nothing in the next twelve iterations beat it, and its own child
(3) scored 4 points lower. Every accepted candidate sits above the seed's
single draw, which is what the winner's curse predicts when the seed's
score is itself a low draw (see "Results": v1's identical memory scored
0.3798 in stage 1). Read against the full-build re-score (-1.2 vs v1), the
whole column above is noise around the seed.

## Before/after prompt diff

Winner committed as `src/amem_gepa/prompts/note_construction.run008-proxy.txt`
(on record, not adopted; `vN` names are for accepted stage winners). It is
candidate 1 above. Against `prompts/note_construction.v1.txt` the rewrite
does two things: it appends to v1's opening instruction a list of detail
types to preserve ("temporal frequencies, locations, and precise relational
states", "avoid vague generalizations", "dates/times, entities, and
relations the question hinges on need to be recoverable") -- the last
sentence is lifted verbatim from the adapter's own reflection feedback
(0015) -- and it collapses two line breaks (the format header onto the
first paragraph, `{content}` onto its label). The section format and the
three headers are unchanged.

```diff
1,3c1
< Analyze the provided content and generate retrieval-optimized metadata based on the text. Ensure that specific entity names (people, organizations), distinct events, and critical offers or actions are captured in the output sections so they can be matched against future questions asking about them. Do not omit specific details necessary for query recall.
< 
< Respond using EXACTLY this format (one section per header):
---
> Analyze the provided content and generate retrieval-optimized metadata based on the text. Ensure that specific entity names (people, organizations), distinct events, and critical offers or actions are captured in the output sections so they can be matched against future questions asking about them. Do not omit specific details necessary for query recall such as temporal frequencies, locations, and precise relational states. Avoid vague generalizations that dilute semantic meaning. Dates/times, entities, and relations the question hinges on need to be recoverable from them. Respond using EXACTLY this format (one section per header):
9,10c7
< Content for analysis:
< {content}
\ No newline at end of file
---
> Content for analysis: {content}
\ No newline at end of file
```

## Cost

Run artefacts are committed under `docs/experiments/008/` (`summary.json`,
`adapter_stats.json`, `run_log.json`, `candidates.json`, and the full-build
re-score `val-rescore-vs-v1.md`); caches, pickles and progress logs stay in
`results/`.

Local Ollama (`qwen3.5:9b`), $0 API spend.

Training, `summary.json`:

| | |
|---|---|
| wall-clock | 13,032 s = **3.6 h** (stage 1, full builds, same budget: 26.3 h; 004: 6.3 days) |
| memory builds | **0** fresh, 12 cache hits (v1's builds from stages 1–2) |
| proxy evaluations | 44, re-noting 5,282 notes in total (~120 per evaluation) |
| QA | 1,218 questions, 5,675 s (~4.7 s/question) |
| LLM calls | 7,718 = 5,282 re-notes + 2 × 1,218 QA |
| metric calls | 880 / 800 budget, 32 evaluations |

Full-build validation re-score: 2 fresh builds (5,096 s, ~42 min each) +
928 questions (5,048 s) = **2.8 h**.

## Conclusion

Against the proposal's criteria: no improvement; nothing regressed beyond
noise; cost reported. Two findings matter more than the null:

1. **The winner's curse is large on this validation set.** The same memory
   scored 0.3798 as a selected winner and 0.3309 as a fresh seed. Every
   `best_val_aggregate` this project has reported (004: 0.3784, 005:
   0.3798, 006: 0.3668, this run: 0.3782) is a max over noisy draws and
   overstates the candidate. The honest number for a winner is a fresh
   re-evaluation, and the tooling should produce one automatically at the
   end of every run (re-answer the top 2–3 candidates once more on
   validation and print those next to GEPA's).
2. **Answer noise is the bottleneck, and it is a parameter.** QA runs at
   the paper's temperatures (0.7; 0.5 for adversarial). That must stay for
   the test comparison, but nothing requires it for the *training signal*.
   Deterministic answering during training would shrink the per-question
   noise that currently dominates both the 2-group acceptance gate and the
   validation ranking, at zero cost. Proposed as the next change, with an
   ADR, ahead of a bigger budget or a stronger coach.

What the proxy bought: a stage in 3.6 h instead of 26, which is what makes
both fixes above affordable to test (a 4-group minibatch and
every-element acceptance at ~20 min per iteration instead of hours).

Note construction itself looks close to saturated for this model after
stage 1: two passes, the second finding nothing. The next training effort
should go to the evolution prompts, with the noise fixes in place first.

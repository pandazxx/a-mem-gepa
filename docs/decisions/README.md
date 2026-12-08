# Architecture decision records

One file per decision, numbered in the order they were made. ADR bodies are
never rewritten -- they record what was known and decided at the time. When a
later decision invalidates an earlier one, the earlier ADR's **Status**
section is updated to say so and point forward; the body stays as history.

"Measured path" below means the code behind every reported number:
`just reproduce` / `just k-sweep` (the paper-reproduction pipeline, 0013) and
GEPA optimization on that same pipeline (0014/0015). "Legacy pipeline" means
the `agiresearch/A-mem` library harness (`amem_adapter.py`, `evaluate.py`,
`metrics.py`) behind `just demo` / `just baseline`, kept as a development loop
but behind no reported result.

| ADR | Title | Status (2026-11-22) |
|-----|-------|---------------------|
| [0001](0001-base-repo-and-benchmark.md) | Base A-MEM repo and benchmark choice | Partially superseded by 0013/0014. LoCoMo still the benchmark; the system under test is now `WujiangXu/AgenticMemory`. |
| [0002](0002-optimization-targets.md) | Which prompts GEPA optimizes | Partially superseded by 0014 and 0019. Verbatim baseline stands; the candidate is 4 repro-pipeline prompts, not 2 library prompts, and they are now optimized one per run (0019), not jointly. |
| [0003](0003-model-routing.md) | Model routing via LiteLLM | Partially superseded by 0013/0014/0021. The measured path uses `PAPER_REPRO_*`; Ollama and Anthropic coaches use native clients (0021); LiteLLM routes the legacy pipeline and any other coach. |
| [0004](0004-train-val-test-split.md) | LoCoMo train/val/test split | Accepted. Governs GEPA (0015), not `just reproduce` (full dataset). |
| [0005](0005-reproduction-model.md) | Model for the reproduction sanity check | Superseded by 0013 + experiments 001/002. Reproduction ran on the paper's code; the verified baseline is GPT-4o-mini. |
| [0006](0006-qa-answer-prompt.md) | Fixed, non-optimized QA-answering prompt | Superseded by 0013/0014. The paper's own QA prompts exist and are what is held fixed; `qa_answer.txt` is legacy-only. |
| [0007](0007-resumable-eval-runs.md) | Resumable, progress-reporting eval runs | Legacy pipeline only. Measured path resumes via per-conversation pickles + QA progress log (0013) and the build cache (0015). |
| [0008](0008-demo-before-reproduction.md) | A small demo run before the full reproduction | Superseded by 0015's smoke mode for the measured path; `just demo` is a legacy dev tool. |
| [0009](0009-rouge-tokenization-fix.md) | ROUGE-L tokenization bug and cache-freshness fix | Superseded by 0010/0013. ROUGE-L is not the reported metric; the ADR's numbers used the pre-0010 category labels. |
| [0010](0010-paper-exact-f1-and-category-fix.md) | Paper-exact F1; category-label fix | Partially superseded by 0013. Category-label fix stands; the scoring port (from `snap-research/locomo`) is legacy-only. |
| [0011](0011-demo-tracing.md) | Verbose tracing for `just demo` | Legacy pipeline only. Measured path traces via `paper_repro.py` logging (0016) and `gepa_adapter.py` trace recording. |
| [0012](0012-evolution-decision-guard.md) | Reject fabricated evolution decisions | Legacy pipeline only. The guarded bug is specific to `agiresearch/A-mem`; not present in the repro code (0013). |
| [0013](0013-paper-reproduction-pipeline.md) | A separate, faithful paper-reproduction pipeline | Accepted. Its open questions were closed by 0014 (prompt count) and 0015 (adversarial training direction). |
| [0014](0014-gepa-targets-repro-pipeline.md) | GEPA optimizes the repro pipeline's four prompts | Accepted; component selection refined by 0019 (one prompt per run instead of round-robin). |
| [0015](0015-gepa-training-method.md) | GEPA training method | Accepted. |
| [0016](0016-disable-ollama-thinking-mode.md) | Disable Ollama thinking mode for the repro pipeline | Accepted; `think=False` is the default of a config knob since 0021 (`paper_repro.thinking`). |
| [0017](0017-gepa-local-model-progress-and-resume.md) | GEPA on a local Ollama model: thinking-mode parity, progress/ETA, mid-build resume | Accepted. |
| [0018](0018-held-out-test-comparison.md) | Held-out test comparison on the repro pipeline, paired bootstrap, paper metrics | Accepted. Also the gate between 0019's stages. |
| [0019](0019-sequential-single-prompt-training.md) | Train one prompt at a time, the other three frozen; note construction first | Accepted. Stage 1 done (experiments/005). |
| [0020](0020-proxy-evaluation-for-note-construction.md) | Train note construction without full rebuilds: re-note question-relevant notes on a seed-built memory | Accepted after calibration (2026-11-29). `--proxy competitors` recommended for note-construction stages; winners still re-scored with full builds. |
| [0021](0021-thinking-mode-config-and-claude-coach.md) | Configurable thinking mode; Claude as the coach through the official SDK | Accepted. |
| [0022](0022-training-signal-noise-control.md) | Training-signal noise control: deterministic QA for training rollouts, every-group acceptance, fresh run-end re-score | Accepted. Test comparison keeps the paper's temperatures. |

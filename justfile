set dotenv-load := true

default:
    @just --list

# Install/sync Python dependencies. Initializes both git submodules first:
# external/a-mem is an editable uv dependency (pyproject.toml), so with an
# empty submodule `uv sync` fails with "does not appear to be a Python
# project"; the repro pipeline needs external/agentic-memory-repro too.
setup:
    git submodule update --init --recursive
    uv sync

# Fast end-to-end sanity demo: one truncated conversation, a few questions
# (docs/decisions/0008) -- run this before `just baseline`, not instead of it.
# Traces note construction/evolution/retrieval/answer by default
# (docs/decisions/0011); run `uv run python scripts/run_demo.py --no-trace`
# directly for the quieter Q/A-only view.
demo config="configs/base.yaml" max_turns="15" max_questions="5":
    uv run python scripts/run_demo.py --config {{config}} --max-turns {{max_turns}} --max-questions {{max_questions}}

# Evaluate A-MEM with the original, unmodified paper prompts
baseline config="configs/base.yaml":
    uv run python scripts/run_baseline.py --config {{config}}

# Faithful, full-dataset reproduction of the paper's own benchmark
# (docs/decisions/0013) -- uses WujiangXu/AgenticMemory's own code
# (external/agentic-memory-repro/), not our approximation. This is the
# number to compare against the paper's table, not `just baseline`.
reproduce config="configs/base.yaml":
    uv run python scripts/run_paper_reproduction.py --config {{config}}

# K-sweep for the paper-reproduction pipeline (docs/decisions/0013,
# docs/experiments/001) -- finds the best retrieve_k for a fixed
# backend/model, reusing memories cached by `just reproduce`. NOT free:
# re-runs QA-answering at every k (see scripts/run_k_sweep.py's module
# docstring for the cost breakdown) -- confirm budget before running.
k-sweep config="configs/base.yaml":
    uv run python scripts/run_k_sweep.py --config {{config}}

# Run a GEPA optimization job (costs real API calls — confirm budget first).
# Without extra args this only PRINTS the run plan; append `--yes` to start:
#   just gepa-optimize configs/base.yaml --yes
gepa-optimize config="configs/base.yaml" *args="":
    uv run python scripts/run_gepa_optimize.py --config {{config}} {{args}}

# GEPA on ONE memory prompt, the other three frozen at the seed
# (docs/decisions/0019). Run the stages in order, each seeded from the
# previous stage's committed winner; without --yes this only prints the plan:
#   just gepa-optimize-component note_construction --yes
#   just gepa-optimize-component evolution_decision \
#       --seed-file note_construction=src/amem_gepa/prompts/note_construction.v1.txt --yes
# For the note_construction stage, `--proxy evidence|competitors` scores
# candidates on the seed-built memory with only the question-relevant notes
# re-constructed (docs/decisions/0020; ~4-20 min per rollout instead of ~90):
#   just gepa-optimize-component note_construction --proxy competitors --yes
#   just gepa-test-eval results/<run>/best_candidate --split val --yes   # full-build re-score
# Config is fixed to configs/base.yaml so flags can follow the component;
# pass `--config other.yaml` in the flags to override (the last --config wins).
gepa-optimize-component component *args="":
    uv run python scripts/run_gepa_optimize.py --config configs/base.yaml --component {{component}} {{args}}

# Tiny GEPA sanity run on truncated conversations (gepa_smoke config
# section) -- validates the whole loop before committing days to a real
# run. Numbers are meaningless; plumbing only. Still needs --yes to start:
#   just gepa-smoke configs/base.yaml --yes
gepa-smoke config="configs/base.yaml" *args="":
    uv run python scripts/run_gepa_optimize.py --config {{config}} --smoke {{args}}

# LEGACY library pipeline only (agiresearch/A-mem, 2-prompt candidates with
# note_construction.txt + evolution.txt; docs/decisions/0013). It CANNOT run a
# 4-prompt GEPA candidate and is behind no reported number -- for the real
# held-out comparison use `just gepa-test-eval` below.
eval candidate config="configs/base.yaml":
    uv run python scripts/run_eval.py --candidate {{candidate}} --config {{config}}

# LLM format-failure statistics for a run: task-model replies the parsers
# could not use (per prompt kind, from cached build traces) and coach
# rewrites that failed template validation.
#   just gepa-failures results/gepa_evolution_decision_<ts>
gepa-failures run_dir *args="":
    uv run python scripts/gepa_failure_stats.py {{run_dir}} {{args}}

# One-time: move a build cache written before it was keyed by backend/model
# into the keyed layout, asserting which model built it. Dry run without --yes.
#   just migrate-gepa-cache ollama qwen3.5:9b --yes
migrate-gepa-cache backend model *args="":
    uv run python scripts/migrate_gepa_cache.py {{backend}} {{model}} {{args}}

# Held-out test comparison on the paper-reproduction pipeline (docs/decisions/
# 0018): the paper's baseline prompts vs. a GEPA candidate directory (the 4
# files under results/<run>/best_candidate/), every question of the 3 test
# conversations, the paper's metric suite, both adversarial readings, paired
# bootstrap CI. Costs ~6 memory builds; needs --yes to start:
#   just gepa-test-eval results/gepa-qwen35-9b-v1/best_candidate --yes
# Config is fixed to configs/base.yaml here (unlike the other recipes) so that
# flags can follow the candidate directly; pass `--config other.yaml` in the
# flags to override (the last --config wins). For a stage gate (docs/decisions/
# 0019) compare against the PREVIOUS stage's winner instead of the paper:
#   just gepa-test-eval results/<stage2>/best_candidate --baseline-dir results/<stage1>/best_candidate --yes
gepa-test-eval candidate *args="":
    uv run python scripts/run_gepa_test_eval.py --config configs/base.yaml --candidate {{candidate}} {{args}}

# Regenerate the LoCoMo train/val/test split manifest (see docs/decisions/0004)
split:
    uv run python scripts/make_locomo_split.py --out configs/locomo_split.json

# Recompute a results/<run_label>/<split>.json's summaries with the current
# metrics.py, no LLM calls -- for when metrics.py changes after a run already
# finished (e.g. a scoring bug fix) and redoing the run isn't practical
rescore results_path:
    uv run python scripts/rescore.py {{results_path}}

test:
    uv run pytest

lint:
    uv run ruff check src scripts tests

fmt:
    uv run ruff format src scripts tests

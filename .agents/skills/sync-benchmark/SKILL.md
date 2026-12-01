---
name: sync-benchmark
description: >-
  Audits benchmark logs in `benchmark/logs/` (BIRD Mini-Dev and Spider 2.0-Lite)
  against exported `group_by_vibes` metrics and measurements, wires new
  evaluators into `benchmark/bird_eval.py` and `benchmark/spider2_lite_eval.py`
  when needed, re-scores model outputs with the latest package code, and updates
  the comparative evaluation reports in `benchmark/README.md`. Use when logs
  change, new models are evaluated, or package metrics or versions change.
---

# Sync Benchmark (`sync-benchmark`)

Keep `benchmark/logs/*_scores.json` and the comparative evaluation reports
(**BIRD Mini-Dev** and **Spider 2.0-Lite**) in `benchmark/README.md`
synchronized with the current `group_by_vibes` package evaluators, version, and
benchmark logs using [`sync_examples.py`](./scripts/sync_examples.py).

## Steps

1. **Audit evaluators and logs (`audit`)**:

   ```bash
   uv run python .agents/skills/sync-benchmark/scripts/sync_examples.py audit
   ```

   * Checks every `compute_*` evaluator exported in
     `src/group_by_vibes/__init__.py` against the evaluator keys emitted by both
     `benchmark/bird_eval.py score` and `benchmark/spider2_lite_eval.py score`.
   * Lists every `benchmark/logs/*.jsonl` run (`bird_*.jsonl` and
     `spider2_lite_*.jsonl`) with benchmark type, row counts, model IDs,
     dialects, probe status (`*_probe.jsonl`), and whether its `_scores.json`
     file is missing or stale.
   * If `audit` exits non-zero because a newly added package evaluator is not
     yet wired into `benchmark/bird_eval.py` or `benchmark/spider2_lite_eval.py`,
     update `run_score` in both runners (keeping zero ML imports in `score`),
     extend `scripts/sync_examples.py` if custom report formatting is needed,
     and re-run `audit` until it exits `0`.

2. **Re-score all logs and update tables (`run --update-readme`)**:

   ```bash
   uv run python .agents/skills/sync-benchmark/scripts/sync_examples.py run --update-readme
   ```

   * Re-scores `benchmark/fixtures/bird_sample.jsonl` to
     `benchmark/logs/bird_sample_scores.json` and every non-probe
     `benchmark/logs/*.jsonl` to `benchmark/logs/<stem>_scores.json`, dispatching
     `bird_*.jsonl` to `benchmark/bird_eval.py score` and `spider2_lite_*.jsonl`
     to `benchmark/spider2_lite_eval.py score`.
   * Regenerates the BIRD Markdown tables in `benchmark/README.md` under
     `## Comparative Evaluation Report` (or `## Sample Evaluation Report`), and
     (when `spider2_lite_*.jsonl` logs are present) regenerates
     `## Spider 2.0-Lite Comparative Evaluation Report` (with per-dialect
     BigQuery / Snowflake / SQLite breakdowns and `failure_counts`), ordered
     left-to-right from greater `SQL-BLEU` to lower `SQL-BLEU`.
   * Preserves the downstream structure in `benchmark/README.md`:
     1. `## Comparative Evaluation Report` tables -> `### Key Comparative Takeaways` -> `## Comparison with Official BIRD Benchmark Evaluation`
     2. `## Spider 2.0-Lite Comparative Evaluation Report` tables -> `### Key Comparative Takeaways` -> `## Comparison with Official Spider 2.0-Lite Benchmark Evaluation`

3. **Refresh CLI commands and prose takeaways in `benchmark/README.md`**:

   * If new non-probe model logs were added to `benchmark/logs/`, ensure
     `### 1. Generate Model Outputs` includes their `generate` and `tail -f`
     commands (omitting `--sample-size` so full splits remain the default) and
     `### 2. Offline Re-Scoring` includes their `score --output ...json` command.
   * Keep all models ordered from **greater `SQL-BLEU` to lower `SQL-BLEU`**
     both **left-to-right** (tables, metadata, inline model lists) and
     **top-to-bottom** (`generate`, `tail -f`, and `score` command blocks).
   * Update both `### Key Comparative Takeaways` subsections (BIRD Mini-Dev and
     Spider 2.0-Lite) so observations, paired wins, failure deltas, and metric
     trade-offs reflect the freshly generated tables and any newly added
     evaluators.
   * **Latest Version Reporting:** `benchmark/README.md` MUST explicitly report
     the latest `group_by_vibes` (`group_by_vibes.__version__`) and `sqlglot`
     versions used to score the benchmark under `### Run Metadata`
     (`* **Extractor & Versions:** \`<extractor>\`, \`group_by_vibes\` \`<version>\`, \`sqlglot\` \`<sqlglot_version>\``).
     `sync_examples.py run --update-readme` emits this line from the freshly
     re-scored JSON reports, and `sync_examples.py verify` fails if the line is
     missing or stale.
   * **Report exclusions & hygiene**: Never include `Syntax Valid`,
     `Schema Grounded`, `syntax_valid_rate`, or `schema_grounded_rate` anywhere
     in `benchmark/README.md`, and keep zero `/Users/` paths, `artifacts/` paths,
     `llmsql` references, or promotional adjectives.

4. **Verify (`verify` and repo checks)**:

   ```bash
   uv run python .agents/skills/sync-benchmark/scripts/sync_examples.py verify
   uv run ruff check src/ tests/ benchmark/ .agents/skills/sync-benchmark/scripts/
   uv run pytest -v
   ```

   Confirm every non-probe log has fresh scores matching the current
   `group_by_vibes` and `sqlglot` versions, the structured
   `* **Extractor & Versions:**` line in `benchmark/README.md` reports those
   latest versions, `benchmark/README.md` passes all exclusion and hygiene
   checks, linting passes, and all tests pass.

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.5] - 2026-12-11

### Added

- **LangSmith Eval Example Documentation (`docs/mkdocs/langsmith-eval-example.md`, `mkdocs.yml`, `docs/mkdocs/index.md`):** Added a quickstart guide demonstrating how to connect `group-by-vibes` to a traced LangChain + LangGraph + LangSmith batch evaluation workflow against a LangSmith-hosted golden dataset (with optional thread-safe per-trace row scoring, framework-agnostic framing, and verified executable doc snippets).

## [0.2.4] - 2026-12-08

### Added

- **Qwen4-35B-A3B Benchmark Evaluations (`benchmark/logs/`, `benchmark/README.md`):** Added full 500-row BIRD Mini-Dev SQLite (`0.4342` `SQL-BLEU`, `#1`; `4.2%` `Exact Match Accuracy`, `#1`; `95.4%` `Valid SQL Rate`) and 250-row Spider 2.0-Lite multi-dialect (`0.1504` `SQL-BLEU`, `#1`; `47.6%` `Valid SQL Rate`) evaluations in `BF16` with thinking disabled for `Qwen/Qwen4-35B-A3B`, plus updated Model Specifications (`56.82B` total / `35B` MoE `3B` active + `20B` N-gram + `2B` MTP, `113.65 GB` / `105.84 GiB`, `33` shards) and comparative takeaways.
- **Qwen4 Tokenizer & vLLM Runner Flags (`benchmark/bird_eval.py`, `benchmark/spider2_lite_eval.py`):** Added Python chat-template detection (`_has_python_chat_template`) for tokenizers without a Jinja `chat_template` string (such as `Qwen4Tokenizer`) and added `--trust-remote-code`, `--language-model-only`, `--kv-cache-dtype`, `--gpu-memory-utilization`, and `--max-num-seqs` flags with unit tests.

### Changed

- **Colab CLI Skill Policy (`.agents/skills/colab-cli/`):** Enforced strictly CLI-only Google Colab execution and explicit WebSocket proxy error handling in `SKILL.md` and skill documentation tests.

## [0.2.3] - 2026-12-01

### Changed

- **Documentation Site Homepage (`docs/mkdocs/index.md`):** Aligned the MkDocs homepage introduction with the three-paragraph `README.md` project overview.

## [0.2.2] - 2026-12-01

### Changed

- **Single-Source Benchmarks Documentation (`docs/mkdocs/benchmarks.md`, `mkdocs.yml`, `.github/workflows/docs.yml`):** Enabled `pymdownx.snippets` so the MkDocs Benchmarks page renders the full `benchmark/README.md` directly (including CLI usage, model specifications, BIRD Mini-Dev and Spider 2.0-Lite breakdowns, and official benchmark comparisons), added `benchmark/README.md` to the GitHub Pages workflow trigger, and updated `sync-docs`, `release`, and tests accordingly.

## [0.2.1] - 2026-12-01

### Added

- **Spider 2.0-Lite Multi-Dialect Benchmark Suite (`benchmark/spider2_lite_eval.py`):** Isolated reference benchmark harness across BigQuery, Snowflake, and SQLite (`250` public-gold tasks across `105` databases, plus `--no-gold-only` for all `547` tasks), offline score reports, dialect breakdowns, and official Spider 2.0-Lite comparison analysis in `benchmark/README.md` and `docs/mkdocs/benchmarks.md`.
- **Expanded 11-Model Evaluations (`benchmark/logs/`):** Full 500-row BIRD Mini-Dev SQLite and 250-row Spider 2.0-Lite evaluations for `Qwen/Qwen3.8-27B (thinking off)`, `thinkingmachines/Inkling-2-Mini (thinking off)`, and `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)`, plus Spider 2.0-Lite evaluations for all 8 existing models.
- **Model Specifications Table (`benchmark/README.md`):** Parameter counts, active architectures, Hub weight precision, total `.safetensors` sizes (`GB` / `GiB`), and shard counts across all 11 benchmarked models.
- **Thinking-Off Generation Flag (`--no-enable-thinking`):** Added `--no-enable-thinking` in `benchmark/bird_eval.py` and `benchmark/spider2_lite_eval.py`, supporting both `enable_thinking=False` templates and `reasoning_effort="none"` with `<|message_model|><|content_text|>` answer prefill for Inkling-2-style templates.

### Changed

- **Benchmark & Docs Sync Skills (`.agents/skills/`):** Updated `sync-benchmark` and `sync-docs` for Spider 2.0-Lite cohorts, `(thinking off)` labels, independent BIRD and Spider 2.0-Lite takeaway/official comparison sections, and strict latest version verification; updated `colab-cli` to v1.4.0 and refreshed `README.md` description.

### Fixed

- **Prompt-Opened Reasoning Block Extraction (`src/group_by_vibes/extract.py`):** Strip prompt-opened `</think>` blocks in `extract_fenced_or_last_sql`.
- **Large Spider 2.0-Lite Schema CSV Parsing (`benchmark/spider2_lite_eval.py`):** Raised `csv.field_size_limit` for large `DDL.csv` cells.

## [0.2.0] - 2026-11-29

### Added

- **32B Model Benchmark Evaluations (`benchmark/`):** Added 500-row BIRD Mini-Dev SQLite evaluations and offline score reports for `Qwen/Qwen2.5-Coder-32B-Instruct` (new #1 overall `0.3776` SQL-BLEU, `3.0%` Exact Match), `seeklhy/OmniSQL-32B` (`0.3699` SQL-BLEU, `95.4%` Valid SQL Rate), and `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` (`0.2766` SQL-BLEU, `93.8%` Valid SQL Rate).
- **Official BIRD Benchmark Comparative Analysis:** Added a dedicated analytical section to `benchmark/README.md` comparing `group_by_vibes` offline AST structural metrics against official BIRD Execution Accuracy (EX) and Valid Efficiency Score (VES).
- **Google Colab Automation Skill:** Added `.agents/skills/colab-cli` managing remote GPU/TPU execution and life-cycle with offline tests and contracts.

### Changed

- **Benchmark Directory Relocation:** Renamed `examples/` to `benchmark/` (`benchmark/bird_eval.py`, `benchmark/fixtures/`, `benchmark/logs/`, `benchmark/README.md`), added `[project.optional-dependencies] benchmark` in `pyproject.toml`, and aligned all docs, skills, tests, and CI workflows.
- **Model Ordering Policy:** Enforced descending `SQL-BLEU` ordering left-to-right across summary tables and top-to-bottom across CLI blocks in `benchmark/README.md` and `docs/mkdocs/benchmarks.md`.

### Removed

- **XiYanSQL-3B Preset & Logs:** Removed `XiYanSQL-3B` pending model-native M-Schema formatting support (#3).

## [0.1.3] - 2026-11-25

### Added

- **Release & Documentation Sync Skills (`.agents/skills/`):** Added `release` (`.agents/skills/release/scripts/release.py`) and `sync-docs` (`.agents/skills/sync-docs/scripts/sync_docs.py`) workspace skills with offline unit tests (`tests/test_release_and_sync_docs.py`), widened CI `ruff` linting to `.agents/skills/`, and wired `sync_docs.py verify` into `.github/workflows/ci.yml`.

### Changed

- **PyPI Installation Docs & Site Links (`README.md`, `docs/mkdocs/index.md`, `mkdocs.yml`):** Updated installation instructions from `git+https://...` to `uv add group-by-vibes` / `pip install group-by-vibes`, added the PyPI badge and homepage link in `README.md` and `docs/mkdocs/index.md`, added GitHub/PyPI footer links in `mkdocs.yml`, and aligned `CONTRIBUTING.md` and `.github/PULL_REQUEST_TEMPLATE.md` verification commands with CI.

### Fixed

- **README Example Typo (`README.md`):** Fixed the table alias typo (`o.user_id` -> `ord.user_id`) in the Component/Exact Matching example so it outputs `1.0` as documented.

## [0.1.0] - 2026-11-25

### Added

- **`ComponentMatching` (`load("component_matching")`, `compute_component_matching`) and `ExactMatching` (`load("exact_matching")`, `compute_exact_matching`):** Dialect-general, bug-fixed `sqlglot` AST adaptations of Yu et al. (2018) Component Matching and Exact Matching sharing `src/group_by_vibes/matching.py`, supporting 12 SQL component keys (`select`, `select(no AGG)`, `where`, `where(no OP)`, `group(no Having)`, `group`, `order`, `and/or`, `IUEN`, `keywords`, `cte`, `join_on`), corrected corpus F1 / `and/or` denominators / hardness aggregate counting, Spider value-blind defaults with opt-in strict flags (`ignore_values`, `ignore_distinct`, `include_limit_value`, `include_join_conditions`, `skip_unparseable_predictions`), optional per-query `schema` and union-find `foreign_keys` (`kmap`) equivalence collapse, and `ForeignKeyPair` / `ForeignKeysLike` exports.
- **Reference Benchmark & Report Sync (`examples/`):** Added DDL foreign-key extraction (`_ddl_to_foreign_keys`) and Component/Exact Matching scoring in `examples/bird_eval.py`, plus `**Exact Match Accuracy**`, `### Component Matching F1`, and per-difficulty Exact Match reporting in `.agents/skills/sync-examples/scripts/sync_examples.py`.
- **Documentation Site (`docs/mkdocs/`, `mkdocs.yml`):** Material for MkDocs documentation site and automated GitHub Pages deployment (`.github/workflows/docs.yml`).
- **PyPI Packaging & Release Automation:** Added complete PyPI metadata (PEP 639 `license-files`, author, classifiers, project URLs), lean sdist rules excluding `examples/`/`docs/`/`.agents/`, PEP 561 `py.typed` marker, absolute README asset/file links, and OIDC Trusted Publishing workflow (`.github/workflows/publish.yml`).

## [0.0.1] - 2026-11-24

Initial public pre-release of **group-by-vibes** — a standalone, `sqlglot`-only Python package for deterministic Text2SQL (NL2SQL) evaluation mirroring the Hugging Face `evaluate` interface.

### Added

- **Core Evaluator API (`src/group_by_vibes/`):** Synchronous `Metric` / `Measurement` lifecycle (`load`, `add`, `add_batch`, `compute`, `reset`) layered over stateless `compute_*` functions, with `sqlglot>=30.0.0,<31.0.0` as the sole runtime dependency.
- **`SqlBleu` (`load("sql_bleu")`, `compute_sql_bleu`, `sentence_sql_bleu`):** Reference-based AST-canonicalized corpus and sentence SQL-BLEU metric (Chen et al., 2019) with commutative expression sorting and parse-rate reporting.
- **`ValidSqlRate` (`load("valid_sql_rate")`, `compute_valid_sql_rate`):** Reference-free lenient dialect-aware SQL syntax validator and optional per-query schema grounding check with 8-key `failure_counts`.
- **`WildcardDetector` (`load("wildcard_detector")`, `compute_wildcard_detector`):** Reference-free AST projection wildcard detector (`SELECT *`, `table.*`, `* EXCEPT`/`EXCLUDE`), ignoring `COUNT(*)`, `EXISTS (SELECT * ...)`, `RETURNING *`, and `*` arithmetic.
- **Shared Utilities:** Optional SQL extraction (`extract_fenced_or_last_sql`, regex/callable `extractor` support), dialect normalization (`normalize_dialect`), and qualified table parsing (`split_qualified_table`).
- **Reference Benchmark (`examples/`):** Isolated `birdsql/bird_mini_dev` CLI (`examples/bird_eval.py`) supporting `qwen-3b`, `xiyansql-3b`, and `finer-sql-3b` presets, bundled 5-row fixture, 500-row SQLite Qwen/XiYanSQL logs and score reports, comparative report in `examples/README.md`, and `.agents/skills/sync-examples/`.
- **CI, Governance & Brand Assets:** GitHub Actions CI (`.github/workflows/ci.yml` running `ruff`, `mypy`, `pytest --cov`, core smoke checks, and package builds across Python 3.10–3.12), `CONTRIBUTING.md`, `.github/CODEOWNERS`, issue/PR templates, and reproducible multi-platform brand assets under `docs/assets/`.

[Unreleased]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.4...HEAD
[0.2.4]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/felipepenha/group-by-vibes/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/felipepenha/group-by-vibes/compare/v0.1.2...v0.1.3
[0.1.0]: https://github.com/felipepenha/group-by-vibes/compare/v0.0.1...v0.1.0
[0.0.1]: https://github.com/felipepenha/group-by-vibes/releases/tag/v0.0.1

[Unreleased]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.5...HEAD
[0.2.5]: https://github.com/felipepenha/group-by-vibes/compare/v0.2.4...v0.2.5

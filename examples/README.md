# External Reference Benchmark (`examples/`)

This directory holds reference evaluation scripts for **[birdsql/bird_mini_dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)** across **SQLite**, **PostgreSQL**, and **MySQL**, isolated from `src/group_by_vibes/` so ML and Hub libraries remain outside the core runtime package.

## Subcommands

### 1. Generate Model Outputs (`generate`, requires `examples` extras)

For local laptops and Apple Silicon (16–24 GB unified RAM), use 3B models (`Qwen/Qwen2.5-Coder-3B-Instruct`, `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`, or `griffith-bigdata/FINER-SQL-3B-v2`, each ~6.2 GB in `torch.bfloat16`) or `Qwen/Qwen2.5-Coder-1.5B-Instruct` (~3 GB in `torch.bfloat16`):

```bash
uv sync --extra examples

# Baseline coding model
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_qwen_3b.jsonl \
  --dialect sqlite \
  --model Qwen/Qwen2.5-Coder-3B-Instruct

# SQL-specialized 3B fine-tune
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_xiyansql_3b.jsonl \
  --dialect sqlite \
  --model XGenerationLab/XiYanSQL-QwenCoder-3B-2504

# RL-trained SQL 3B model (FINER-SQL)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_finer_sql_3b.jsonl \
  --dialect sqlite \
  --model griffith-bigdata/FINER-SQL-3B-v2

# RL-trained reasoning SQL 7B model (Snowflake Arctic-Text2SQL-R1-7B, GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Snowflake/Arctic-Text2SQL-R1-7B
```

Omitting `--sample-size` evaluates the full `bird_mini_dev` split (`500` rows for SQLite). You may optionally pass `--sample-size <N>` to run a deterministic stratified subset (for example, `--sample-size 100` with `--seed 42` for a faster benchmark pass, or `--sample-size 3` for a quick probe), or pass `--dialect postgres` or `--dialect mysql` for other dialects. `--model` accepts any Hugging Face repo ID or the built-in presets (`qwen-3b`, `xiyansql-3b`, `finer-sql-3b`).

For single-item HF generation (`--backend hf`, `--batch-size 1`), each row flushes to disk immediately and logs `[i/N]` progress to `stderr`, so you can follow progress live with:

```bash
tail -f examples/logs/bird_qwen_3b.jsonl
# or: tail -f examples/logs/bird_xiyansql_3b.jsonl
# or: tail -f examples/logs/bird_finer_sql_3b.jsonl
# or: tail -f examples/logs/bird_arctic_text2sql_r1_7b.jsonl
```

* **Backends & Batching:** `--backend hf` (default) uses `transformers` with `--batch-size` (default `1`) and `--dtype` (`bfloat16`, `float16`, or `auto`). `--backend vllm` uses `vLLM` (install `vllm` separately for CUDA GPUs or `vllm-tpu` for TPUs) and checkpoints/flushes in chunks controlled by `--batch-size` (default `64`), with optional `--max-model-len` (useful on 32 GB TPUs) and `--prefix-caching` / `--no-prefix-caching`. Batched HF (`--batch-size > 1`) and `--backend vllm` group pending rows by `(db_id, question_id)` to reduce left-padding overhead and improve prefix reuse; changing `--batch-size` or `--backend` can introduce minor `bfloat16` tie-breaking differences.
* **Resuming Interrupted Runs:** Pass `--resume` to skip `question_id` entries already present in `--output` (validating matching `model` and `dialect`, repairing an incomplete trailing JSONL line if present, and appending remaining rows).
* **Sampling:** Evaluates the full split sorted by `question_id` by default, or takes a deterministic stratified sample across `difficulty` (`simple`, `moderate`, `challenging`) when `--sample-size` is specified.
* **Schema Mapping:** Parses `baseline_inference/schemas/<dialect>.json` `CREATE TABLE` DDL via `sqlglot.parse` into per-database `{table: [columns]}` dicts for `ValidSqlRate` / matching qualification and `foreign_keys` (`[child_table.col, parent_table.col]` pairs) for `ComponentMatching` / `ExactMatching` equivalence collapse.
* **Prompting:** Uses `bird_mini_dev`'s `baseline_inference/prompt_template.txt` with `question` and `evidence`.

### 2. Offline Re-Scoring (`score`, zero ML dependencies required)

```bash
uv sync --group dev

# Smoke check on the bundled 5-row fixture
uv run python examples/bird_eval.py score \
  --input examples/fixtures/bird_sample.jsonl \
  --output examples/logs/bird_sample_scores.json

# Score full or sampled model runs to JSON
uv run python examples/bird_eval.py score \
  --input examples/logs/bird_qwen_3b.jsonl \
  --output examples/logs/bird_qwen_3b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_xiyansql_3b.jsonl \
  --output examples/logs/bird_xiyansql_3b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_finer_sql_3b.jsonl \
  --output examples/logs/bird_finer_sql_3b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --output examples/logs/bird_arctic_text2sql_r1_7b_scores.json
```

Omit `--output` to print the JSON report to `stdout` instead of writing a file. Scoring evaluates saved JSONL rows across `SqlBleu`, `ValidSqlRate`, `WildcardDetector`, `ComponentMatching`, `ExactMatching`, and per-`difficulty` slices using `extract_fenced_or_last_sql`.

## Saved JSONL Schema

Each row stores: `question_id`, `db_id`, `difficulty`, `dialect`, `question`, `evidence`, `schema`, `foreign_keys` (emitted on newly generated logs), `gold_sql`, `raw_completion`, `truncated`, `seed`, `model`, `extractor`, `group_by_vibes_version`, and `sqlglot_version`.

## Comparative Evaluation Report (SQLite, Full Split, n=500)

Evaluation on `birdsql/bird_mini_dev` (`sqlite`, `n = 500`): `Snowflake/Arctic-Text2SQL-R1-7B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`.

### Run Metadata

* **Dataset & Split:** `birdsql/bird_mini_dev` (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases)
* **Models Compared:** `Snowflake/Arctic-Text2SQL-R1-7B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.1.3`, `sqlglot` `30.33.0`
* **Score Reports:** `examples/logs/bird_arctic_text2sql_r1_7b_scores.json`, `examples/logs/bird_finer_sql_3b_scores.json`, `examples/logs/bird_qwen_3b_scores.json`, `examples/logs/bird_xiyansql_3b_scores.json`

### Headline Comparison

| Metric | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.3620` | `0.2646` | `0.2130` | `0.1807` |
| **Parsed Queries (SQL-BLEU)** | `496/500` (`99.2%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) | `494/500` (`98.8%`) |
| **SQL-BLEU precisions (1 / 2 / 3 / 4)** | `0.754 / 0.530 / 0.384 / 0.278` | `0.782 / 0.551 / 0.397 / 0.283` | `0.714 / 0.447 / 0.278 / 0.171` | `0.677 / 0.398 / 0.230 / 0.129` |
| **AST Token Length (Pred / Gold)** | `36,344 / 44,598` | `28,062 / 44,147` | `28,252 / 42,364` | `29,311 / 44,071` |
| **Length Ratio / Brevity Penalty** | `0.815` / `0.797` | `0.636` / `0.564` | `0.667` / `0.607` | `0.665` / `0.604` |
| **Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)** | `0.0031 / 0.2192 / 0.3368 / 0.3656 / 0.4863 / 1.0000` | `0.0004 / 0.1431 / 0.2539 / 0.2874 / 0.3967 / 1.0000` | `0.0013 / 0.0948 / 0.1961 / 0.2351 / 0.3177 / 1.0000` | `0.0004 / 0.0895 / 0.1640 / 0.2074 / 0.2695 / 1.0000` |
| **Exact Canonical Matches (`BLEU = 1.0`)** | `1` | `1` | `1` | `1` |
| **Exact Match Accuracy** | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `0.8%` (`4/500`) |
| **Valid SQL Rate** | `96.0%` (`480/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) | `73.6%` (`368/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.0%` (`0/496`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) | `0.0%` (`0/494`) |
| **Truncated Completions** | `9` | `4` | `1` | `2` |

### Component Matching F1

| Component | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: |
| `select` | `0.343` | `0.279` | `0.219` | `0.245` |
| `select(no AGG)` | `0.345` | `0.281` | `0.219` | `0.254` |
| `where` | `0.153` | `0.126` | `0.102` | `0.097` |
| `where(no OP)` | `0.202` | `0.155` | `0.129` | `0.121` |
| `group(no Having)` | `0.486` | `0.420` | `0.352` | `0.389` |
| `group` | `0.355` | `0.303` | `0.215` | `0.253` |
| `order` | `0.148` | `0.097` | `0.085` | `0.092` |
| `and/or` | `0.680` | `0.640` | `0.655` | `0.612` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.299` | `0.241` | `0.271` | `0.247` |
| `cte` | `0.000` | `0.000` | `0.000` | `0.000` |

### Breakdown by Difficulty

| Difficulty | Rows | Arctic-Text2SQL-R1-7B SQL-BLEU | FINER-SQL SQL-BLEU | Qwen SQL-BLEU | XiYanSQL SQL-BLEU | Arctic-Text2SQL-R1-7B Valid SQL | FINER-SQL Valid SQL | Qwen Valid SQL | XiYanSQL Valid SQL | Arctic-Text2SQL-R1-7B Exact Match | FINER-SQL Exact Match | Qwen Exact Match | XiYanSQL Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 8 | `0.4580` | `0.3549` | `0.3167` | `0.2906` | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `100.0%` (`8`) | `25.0%` (`2`) | `12.5%` (`1`) | `25.0%` (`2`) | `12.5%` (`1`) |
| `moderate` | 32 | `0.3619` | `0.3058` | `0.2783` | `0.2526` | `100.0%` (`32`) | `96.9%` (`31`) | `71.9%` (`23`) | `87.5%` (`28`) | `3.1%` (`1`) | `6.2%` (`2`) | `3.1%` (`1`) | `0.0%` (`0`) |
| `challenging` | 460 | `0.3614` | `0.2619` | `0.2091` | `0.1765` | `95.7%` (`440`) | `83.3%` (`383`) | `54.6%` (`251`) | `72.2%` (`332`) | `2.0%` (`9`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) |

### Breakdown by Database

| Database | Rows | Arctic-Text2SQL-R1-7B SQL-BLEU | FINER-SQL SQL-BLEU | Qwen SQL-BLEU | XiYanSQL SQL-BLEU | Arctic-Text2SQL-R1-7B Valid SQL | FINER-SQL Valid SQL | Qwen Valid SQL | XiYanSQL Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california_schools` | 49 | `0.3145` | `0.1682` | `0.1607` | `0.1416` | `87.8%` (`43`) | `46.9%` (`23`) | `22.4%` (`11`) | `55.1%` (`27`) |
| `card_games` | 69 | `0.4072` | `0.3222` | `0.3005` | `0.2157` | `100.0%` (`69`) | `92.8%` (`64`) | `66.7%` (`46`) | `85.5%` (`59`) |
| `codebase_community` | 31 | `0.3062` | `0.2364` | `0.2172` | `0.1852` | `96.8%` (`30`) | `93.5%` (`29`) | `61.3%` (`19`) | `80.6%` (`25`) |
| `debit_card_specializing` | 14 | `0.3081` | `0.2643` | `0.2496` | `0.2123` | `100.0%` (`14`) | `92.9%` (`13`) | `92.9%` (`13`) | `85.7%` (`12`) |
| `european_football_2` | 31 | `0.2559` | `0.1137` | `0.0895` | `0.1042` | `100.0%` (`31`) | `87.1%` (`27`) | `48.4%` (`15`) | `71.0%` (`22`) |
| `financial` | 46 | `0.3977` | `0.2643` | `0.2330` | `0.1843` | `97.8%` (`45`) | `80.4%` (`37`) | `45.7%` (`21`) | `54.3%` (`25`) |
| `formula_1` | 55 | `0.3936` | `0.2930` | `0.1995` | `0.1492` | `100.0%` (`55`) | `89.1%` (`49`) | `58.2%` (`32`) | `78.2%` (`43`) |
| `student_club` | 37 | `0.3153` | `0.2635` | `0.2388` | `0.1523` | `100.0%` (`37`) | `100.0%` (`37`) | `70.3%` (`26`) | `64.9%` (`24`) |
| `superhero` | 50 | `0.4797` | `0.3829` | `0.2117` | `0.2396` | `100.0%` (`50`) | `92.0%` (`46`) | `62.0%` (`31`) | `92.0%` (`46`) |
| `thrombosis_prediction` | 86 | `0.3413` | `0.2573` | `0.2020` | `0.1891` | `86.0%` (`74`) | `75.6%` (`65`) | `55.8%` (`48`) | `69.8%` (`60`) |
| `toxicology` | 32 | `0.3677` | `0.3384` | `0.2639` | `0.2376` | `100.0%` (`32`) | `96.9%` (`31`) | `59.4%` (`19`) | `78.1%` (`25`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: |
| `unknown_column` | `16` | `67` | `184` | `121` |
| `syntax_error` | `4` | `5` | `19` | `5` |
| `unknown_table` | `0` | `7` | `13` | `5` |
| `multi_statement` | `0` | `0` | `3` | `0` |
| `extraction_failed` | `0` | `0` | `0` | `1` |
| `extraction_error` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `0` |
| `command_fallback` | `0` | `0` | `0` | `0` |

### SQL Style & Structural Patterns (`n = 500`)

| Pattern | Gold SQL | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T1`/`T2` table aliases | `93` (`18.6%`) | `5` (`1.0%`) | `0` (`0.0%`) | `286` (`57.2%`) | `427` (`85.4%`) |
| Explicit `INNER JOIN` | `129` (`25.8%`) | `116` (`23.2%`) | `0` (`0.0%`) | `36` (`7.2%`) | `348` (`69.6%`) |
| `WITH` CTEs | `150` (`30.0%`) | `59` (`11.8%`) | `1` (`0.2%`) | `3` (`0.6%`) | `2` (`0.4%`) |
| `CAST(...)` expressions | `145` (`29.0%`) | `18` (`3.6%`) | `11` (`2.2%`) | `11` (`2.2%`) | `39` (`7.8%`) |
| `CASE` / `IIF` conditionals | `116` (`23.2%`) | `88` (`17.6%`) | `81` (`16.2%`) | `89` (`17.8%`) | `93` (`18.6%`) |
| Mean extracted query length (chars) | `371.6` | `358.1` | `244.1` | `287.7` | `251.6` |

### Key Comparative Takeaways

1. **`Arctic-Text2SQL-R1-7B` leads `Valid SQL Rate` (`96.0%`, `480/500`), `SQL-BLEU` (`0.3620`), `Exact Match Accuracy` (`2.4%`, `12/500`), and every `Component Matching` clause:** Across the identical `500` SQLite questions, `Snowflake/Arctic-Text2SQL-R1-7B` outpaces `FINER-SQL` (`84.2%`, `+11.8 pp`), `XiYanSQL` (`73.6%`, `+22.4 pp`), and `Qwen` (`56.2%`, `+39.8 pp`) on `Valid SQL Rate`, lifts `SQL-BLEU` by `+0.0974` over `FINER-SQL` (`0.2646`), doubles `Exact Match` (`2.4%` vs `1.2%` / `1.2%` / `0.8%`), and leads all non-empty component F1 scores (`select` `0.343`, `where` `0.153`, `where(no OP)` `0.202`, `group(no Having)` `0.486`, `group` `0.355`, `order` `0.148`, `and/or` `0.680`, and `keywords` `0.299`). Among the 3B models, `FINER-SQL` remains ahead of `XiYanSQL` and `Qwen` on `Valid SQL Rate`, `SQL-BLEU`, and most clause F1 scores (while `Qwen` edges `FINER-SQL` on `and/or` `0.655` vs `0.640` and `keywords` `0.271` vs `0.241`). All four models score `0.000` F1 on `IUEN` and `cte` despite `Arctic-Text2SQL-R1-7B` emitting `WITH` CTEs on `11.8%` (`59`) of queries (vs `30.0%` in gold SQL and `0.2%`–`0.6%` for the 3B models).
2. **`Exact Match Accuracy` stays low even with `96%` valid SQL (`0.8%`–`2.4%`):** `Arctic-Text2SQL-R1-7B` reaches `2.4%` (`12/500`), vs `1.2%` (`6/500`) for `FINER-SQL` and `Qwen` and `0.8%` (`4/500`) for `XiYanSQL`, with `reference_parse_success_rate = 1.0` (`500/500` gold queries decomposed across all four runs). By difficulty, `Arctic-Text2SQL-R1-7B` achieves `100.0%` valid SQL on `simple` (`8/8`) and `moderate` (`32/32`) and `95.7%` (`440/460`) on `challenging` (`92%` of the split), matching `25.0%` (`2/8`) exact match on `simple` and leading `challenging` at `2.0%` (`9/460` vs `0.7%` / `3/460`). Even under Spider value-blind defaults (`ignore_values=True`), BIRD queries mix multi-table joins, nested conditionals (`CASE`/`IIF`), literal arithmetic (`1.0 * a / b`), and CTEs (`30.0%`), so AST skeletons rarely match end-to-end. Note that `bird_arctic_text2sql_r1_7b.jsonl` applies DDL `foreign_keys` equivalence collapse (`foreign_keys_applied_count == 500`), whereas the older `v0.0.1` 3B JSONL logs predate DDL `foreign_keys` extraction (`foreign_keys_applied_count == 0`).
3. **Error reduction and 4-way agreement:** `Arctic-Text2SQL-R1-7B` cuts `unknown_column` failures to `16` (vs `67` for `FINER-SQL`, `121` for `XiYanSQL`, and `184` for `Qwen`), drops `unknown_table` errors to `0` (vs `7`, `5`, and `13`), and records `4` `syntax_error` failures and `0` `multi_statement` or `extraction_failed` errors. Across all `500` questions, `220` (`44.0%`) pass for all four models, `9` (`1.8%`) fail for all four, and `Arctic-Text2SQL-R1-7B` uniquely passes `28` queries (`5.6%`) where all three 3B models fail (vs `4` unique passes for `FINER-SQL`, `2` for `XiYanSQL`, and `0` for `Qwen`); head-to-head on `Valid SQL Rate`, `Arctic-Text2SQL-R1-7B` beats `FINER-SQL` `67` to `8` (`413` both valid), `XiYanSQL` `117` to `5` (`363` both valid), and `Qwen` `203` to `4` (`277` both valid). On per-example `SQL-BLEU`, `Arctic-Text2SQL-R1-7B` holds the sole top score on `264` questions (`52.8%`), ahead of `FINER-SQL` (`91`, `18.2%`), `Qwen` (`67`, `13.4%`), `XiYanSQL` (`63`, `12.6%`), and `15` ties (`3.0%`).
4. **Length alignment and join/CTE structure lift `SQL-BLEU`:** `FINER-SQL` retains slightly higher unigram–4-gram precisions (`0.782 / 0.551 / 0.397 / 0.283`) than `Arctic-Text2SQL-R1-7B` (`0.754 / 0.530 / 0.384 / 0.278`), yet `Arctic-Text2SQL-R1-7B` scores `+0.0974` higher overall `SQL-BLEU` because its queries average `358.1` chars (vs `371.6` gold and `244.1` for `FINER-SQL`), lifting `length_ratio` to `0.815` (`brevity_penalty` `0.797` vs `0.564`). `Arctic-Text2SQL-R1-7B` also matches gold SQL's explicit `INNER JOIN` rate (`23.2%` vs `25.8%` gold) while avoiding `T1`/`T2` aliases (`1.0%` vs `57.2%` `Qwen`, `85.4%` `XiYanSQL`).
5. **Truncated completions and zero wildcards:** All four models emit `0.0%` projection wildcards (`SELECT *`), and `7` of `9` truncated `Arctic-Text2SQL-R1-7B` completions (along with all `4` truncated `FINER-SQL` completions) still extract to valid SQL via `extract_fenced_or_last_sql`.
6. **Metric complementarity:** `Valid SQL Rate`, `SQL-BLEU`, `ComponentMatching`, and `ExactMatching` capture orthogonal signals—schema grounding vs. AST token overlap vs. per-clause F1 vs. whole-query structural equivalence—and complement execution accuracy (`EX`).

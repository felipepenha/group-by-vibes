# External Reference Benchmark (`examples/`)

This directory holds reference evaluation scripts for **[birdsql/bird_mini_dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)** across **SQLite**, **PostgreSQL**, and **MySQL**, isolated from `src/group_by_vibes/` so ML and Hub libraries remain outside the core runtime package.

## Subcommands

### 1. Generate Model Outputs (`generate`, requires `examples` extras)

For local laptops and Apple Silicon (16–24 GB unified RAM), use 3B models (`griffith-bigdata/FINER-SQL-3B-v2`, `Qwen/Qwen2.5-Coder-3B-Instruct`, or `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`, each ~6.2 GB in `torch.bfloat16`) or `Qwen/Qwen2.5-Coder-1.5B-Instruct` (~3 GB in `torch.bfloat16`):

```bash
uv sync --extra examples

# SQL-specialized 14B model (OmniSQL-14B, GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_omnisql_14b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model seeklhy/OmniSQL-14B

# RL-trained reasoning SQL 7B model (Snowflake Arctic-Text2SQL-R1-7B, GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Snowflake/Arctic-Text2SQL-R1-7B

# Baseline coding 7B model (GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_qwen_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Qwen/Qwen2.5-Coder-7B-Instruct

# RL-trained SQL 3B model (FINER-SQL)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_finer_sql_3b.jsonl \
  --dialect sqlite \
  --model griffith-bigdata/FINER-SQL-3B-v2

# Baseline coding 3B model
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_qwen_3b.jsonl \
  --dialect sqlite \
  --model Qwen/Qwen2.5-Coder-3B-Instruct

# SQL-specialized 3B fine-tune
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_xiyansql_3b.jsonl \
  --dialect sqlite \
  --model XGenerationLab/XiYanSQL-QwenCoder-3B-2504
```

Omitting `--sample-size` evaluates the full `bird_mini_dev` split (`500` rows for SQLite). You may optionally pass `--sample-size <N>` to run a deterministic stratified subset (for example, `--sample-size 100` with `--seed 42` for a faster benchmark pass, or `--sample-size 3` for a quick probe), or pass `--dialect postgres` or `--dialect mysql` for other dialects. `--model` accepts any Hugging Face repo ID or the built-in presets (`finer-sql-3b`, `qwen-3b`, `xiyansql-3b`).

For single-item HF generation (`--backend hf`, `--batch-size 1`), each row flushes to disk immediately and logs `[i/N]` progress to `stderr`, so you can follow progress live with:

```bash
tail -f examples/logs/bird_omnisql_14b.jsonl
# or: tail -f examples/logs/bird_arctic_text2sql_r1_7b.jsonl
# or: tail -f examples/logs/bird_qwen_7b.jsonl
# or: tail -f examples/logs/bird_finer_sql_3b.jsonl
# or: tail -f examples/logs/bird_qwen_3b.jsonl
# or: tail -f examples/logs/bird_xiyansql_3b.jsonl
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
  --input examples/logs/bird_omnisql_14b.jsonl \
  --output examples/logs/bird_omnisql_14b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --output examples/logs/bird_arctic_text2sql_r1_7b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_qwen_7b.jsonl \
  --output examples/logs/bird_qwen_7b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_finer_sql_3b.jsonl \
  --output examples/logs/bird_finer_sql_3b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_qwen_3b.jsonl \
  --output examples/logs/bird_qwen_3b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_xiyansql_3b.jsonl \
  --output examples/logs/bird_xiyansql_3b_scores.json
```

Omit `--output` to print the JSON report to `stdout` instead of writing a file. Scoring evaluates saved JSONL rows across `SqlBleu`, `ValidSqlRate`, `WildcardDetector`, `ComponentMatching`, `ExactMatching`, and per-`difficulty` slices using `extract_fenced_or_last_sql`.

## Saved JSONL Schema

Each row stores: `question_id`, `db_id`, `difficulty`, `dialect`, `question`, `evidence`, `schema`, `foreign_keys` (emitted on newly generated logs), `gold_sql`, `raw_completion`, `truncated`, `seed`, `model`, `extractor`, `group_by_vibes_version`, and `sqlglot_version`.

## Comparative Evaluation Report (SQLite, Full Split, n=500)

Evaluation on `birdsql/bird_mini_dev` (`sqlite`, `n = 500`): `seeklhy/OmniSQL-14B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`.

### Run Metadata

* **Dataset & Split:** `birdsql/bird_mini_dev` (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases)
* **Models Compared:** `seeklhy/OmniSQL-14B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.1.3`, `sqlglot` `30.33.0`
* **Score Reports:** `examples/logs/bird_omnisql_14b_scores.json`, `examples/logs/bird_arctic_text2sql_r1_7b_scores.json`, `examples/logs/bird_qwen_7b_scores.json`, `examples/logs/bird_finer_sql_3b_scores.json`, `examples/logs/bird_qwen_3b_scores.json`, `examples/logs/bird_xiyansql_3b_scores.json`

### Headline Comparison

| Metric | `seeklhy/OmniSQL-14B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.3703` | `0.3620` | `0.2880` | `0.2646` | `0.2130` | `0.1807` |
| **Parsed Queries (SQL-BLEU)** | `495/500` (`99.0%`) | `496/500` (`99.2%`) | `483/500` (`96.6%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) | `494/500` (`98.8%`) |
| **SQL-BLEU precisions (1 / 2 / 3 / 4)** | `0.704 / 0.482 / 0.347 / 0.249` | `0.754 / 0.530 / 0.384 / 0.278` | `0.715 / 0.474 / 0.327 / 0.225` | `0.782 / 0.551 / 0.397 / 0.283` | `0.714 / 0.447 / 0.278 / 0.171` | `0.677 / 0.398 / 0.230 / 0.129` |
| **AST Token Length (Pred / Gold)** | `40,146 / 44,616` | `36,344 / 44,598` | `33,194 / 43,882` | `28,062 / 44,147` | `28,252 / 42,364` | `29,311 / 44,071` |
| **Length Ratio / Brevity Penalty** | `0.900` / `0.895` | `0.815` / `0.797` | `0.756` / `0.725` | `0.636` / `0.564` | `0.667` / `0.607` | `0.665` / `0.604` |
| **Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)** | `0.0238 / 0.2036 / 0.3286 / 0.3543 / 0.4668 / 1.0000` | `0.0031 / 0.2192 / 0.3368 / 0.3656 / 0.4863 / 1.0000` | `0.0009 / 0.1429 / 0.2546 / 0.2852 / 0.3899 / 1.0000` | `0.0004 / 0.1431 / 0.2539 / 0.2874 / 0.3967 / 1.0000` | `0.0013 / 0.0948 / 0.1961 / 0.2351 / 0.3177 / 1.0000` | `0.0004 / 0.0895 / 0.1640 / 0.2074 / 0.2695 / 1.0000` |
| **Exact Canonical Matches (`BLEU = 1.0`)** | `1` | `1` | `1` | `1` | `1` | `1` |
| **Exact Match Accuracy** | `2.4%` (`12/500`) | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `0.8%` (`4/500`) |
| **Valid SQL Rate** | `91.8%` (`459/500`) | `96.0%` (`480/500`) | `72.0%` (`360/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) | `73.6%` (`368/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.0%` (`0/495`) | `0.0%` (`0/496`) | `0.4%` (`2/483`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) | `0.0%` (`0/494`) |
| **Truncated Completions** | `0` | `9` | `3` | `4` | `1` | `2` |

### Component Matching F1

| Component | `seeklhy/OmniSQL-14B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.326` | `0.343` | `0.275` | `0.279` | `0.219` | `0.245` |
| `select(no AGG)` | `0.328` | `0.345` | `0.279` | `0.281` | `0.219` | `0.254` |
| `where` | `0.134` | `0.153` | `0.111` | `0.126` | `0.102` | `0.097` |
| `where(no OP)` | `0.194` | `0.202` | `0.146` | `0.155` | `0.129` | `0.121` |
| `group(no Having)` | `0.481` | `0.486` | `0.444` | `0.420` | `0.352` | `0.389` |
| `group` | `0.342` | `0.355` | `0.311` | `0.303` | `0.215` | `0.253` |
| `order` | `0.149` | `0.148` | `0.105` | `0.097` | `0.085` | `0.092` |
| `and/or` | `0.650` | `0.680` | `0.614` | `0.640` | `0.655` | `0.612` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.292` | `0.299` | `0.270` | `0.241` | `0.271` | `0.247` |
| `cte` | `0.007` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

### Breakdown by Difficulty

| Difficulty | Rows | OmniSQL-14B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | XiYanSQL-QwenCoder-3B-2504 SQL-BLEU | OmniSQL-14B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | XiYanSQL-QwenCoder-3B-2504 Valid SQL | OmniSQL-14B Exact Match | Arctic-Text2SQL-R1-7B Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | FINER-SQL-3B-v2 Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match | XiYanSQL-QwenCoder-3B-2504 Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 8 | `0.5981` | `0.4580` | `0.3621` | `0.3549` | `0.3167` | `0.2906` | `100.0%` (`8`) | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `87.5%` (`7`) | `100.0%` (`8`) | `37.5%` (`3`) | `25.0%` (`2`) | `12.5%` (`1`) | `12.5%` (`1`) | `25.0%` (`2`) | `12.5%` (`1`) |
| `moderate` | 32 | `0.3577` | `0.3619` | `0.3345` | `0.3058` | `0.2783` | `0.2526` | `96.9%` (`31`) | `100.0%` (`32`) | `78.1%` (`25`) | `96.9%` (`31`) | `71.9%` (`23`) | `87.5%` (`28`) | `9.4%` (`3`) | `3.1%` (`1`) | `6.2%` (`2`) | `6.2%` (`2`) | `3.1%` (`1`) | `0.0%` (`0`) |
| `challenging` | 460 | `0.3694` | `0.3614` | `0.2853` | `0.2619` | `0.2091` | `0.1765` | `91.3%` (`420`) | `95.7%` (`440`) | `71.3%` (`328`) | `83.3%` (`383`) | `54.6%` (`251`) | `72.2%` (`332`) | `1.3%` (`6`) | `2.0%` (`9`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) |

### Breakdown by Database

| Database | Rows | OmniSQL-14B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | XiYanSQL-QwenCoder-3B-2504 SQL-BLEU | OmniSQL-14B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | XiYanSQL-QwenCoder-3B-2504 Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california_schools` | 49 | `0.3251` | `0.3145` | `0.1991` | `0.1682` | `0.1607` | `0.1416` | `89.8%` (`44`) | `87.8%` (`43`) | `51.0%` (`25`) | `46.9%` (`23`) | `22.4%` (`11`) | `55.1%` (`27`) |
| `card_games` | 69 | `0.3855` | `0.4072` | `0.3309` | `0.3222` | `0.3005` | `0.2157` | `94.2%` (`65`) | `100.0%` (`69`) | `78.3%` (`54`) | `92.8%` (`64`) | `66.7%` (`46`) | `85.5%` (`59`) |
| `codebase_community` | 31 | `0.3492` | `0.3062` | `0.2720` | `0.2364` | `0.2172` | `0.1852` | `93.5%` (`29`) | `96.8%` (`30`) | `64.5%` (`20`) | `93.5%` (`29`) | `61.3%` (`19`) | `80.6%` (`25`) |
| `debit_card_specializing` | 14 | `0.3299` | `0.3081` | `0.2134` | `0.2643` | `0.2496` | `0.2123` | `100.0%` (`14`) | `100.0%` (`14`) | `100.0%` (`14`) | `92.9%` (`13`) | `92.9%` (`13`) | `85.7%` (`12`) |
| `european_football_2` | 31 | `0.2111` | `0.2559` | `0.1265` | `0.1137` | `0.0895` | `0.1042` | `100.0%` (`31`) | `100.0%` (`31`) | `93.5%` (`29`) | `87.1%` (`27`) | `48.4%` (`15`) | `71.0%` (`22`) |
| `financial` | 46 | `0.4126` | `0.3977` | `0.3511` | `0.2643` | `0.2330` | `0.1843` | `84.8%` (`39`) | `97.8%` (`45`) | `63.0%` (`29`) | `80.4%` (`37`) | `45.7%` (`21`) | `54.3%` (`25`) |
| `formula_1` | 55 | `0.3869` | `0.3936` | `0.2859` | `0.2930` | `0.1995` | `0.1492` | `96.4%` (`53`) | `100.0%` (`55`) | `52.7%` (`29`) | `89.1%` (`49`) | `58.2%` (`32`) | `78.2%` (`43`) |
| `student_club` | 37 | `0.3511` | `0.3153` | `0.2548` | `0.2635` | `0.2388` | `0.1523` | `94.6%` (`35`) | `100.0%` (`37`) | `81.1%` (`30`) | `100.0%` (`37`) | `70.3%` (`26`) | `64.9%` (`24`) |
| `superhero` | 50 | `0.5121` | `0.4797` | `0.3829` | `0.3829` | `0.2117` | `0.2396` | `100.0%` (`50`) | `100.0%` (`50`) | `94.0%` (`47`) | `92.0%` (`46`) | `62.0%` (`31`) | `92.0%` (`46`) |
| `thrombosis_prediction` | 86 | `0.3439` | `0.3413` | `0.2728` | `0.2573` | `0.2020` | `0.1891` | `77.9%` (`67`) | `86.0%` (`74`) | `66.3%` (`57`) | `75.6%` (`65`) | `55.8%` (`48`) | `69.8%` (`60`) |
| `toxicology` | 32 | `0.4107` | `0.3677` | `0.3678` | `0.3384` | `0.2639` | `0.2376` | `100.0%` (`32`) | `100.0%` (`32`) | `81.2%` (`26`) | `96.9%` (`31`) | `59.4%` (`19`) | `78.1%` (`25`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `seeklhy/OmniSQL-14B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unknown_column` | `35` | `16` | `107` | `67` | `184` | `121` |
| `syntax_error` | `5` | `4` | `16` | `5` | `19` | `5` |
| `unknown_table` | `1` | `0` | `16` | `7` | `13` | `5` |
| `multi_statement` | `0` | `0` | `1` | `0` | `3` | `0` |
| `extraction_failed` | `0` | `0` | `0` | `0` | `0` | `1` |
| `extraction_error` | `0` | `0` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `0` | `0` | `0` |
| `command_fallback` | `0` | `0` | `0` | `0` | `0` | `0` |

### SQL Style & Structural Patterns (`n = 500`)

| Pattern | Gold SQL | `seeklhy/OmniSQL-14B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1`/`T2` table aliases | `93` (`18.6%`) | `2` (`0.4%`) | `5` (`1.0%`) | `94` (`18.8%`) | `0` (`0.0%`) | `286` (`57.2%`) | `427` (`85.4%`) |
| Explicit `INNER JOIN` | `129` (`25.8%`) | `56` (`11.2%`) | `116` (`23.2%`) | `12` (`2.4%`) | `0` (`0.0%`) | `36` (`7.2%`) | `348` (`69.6%`) |
| `WITH` CTEs | `150` (`30.0%`) | `133` (`26.6%`) | `59` (`11.8%`) | `27` (`5.4%`) | `1` (`0.2%`) | `3` (`0.6%`) | `2` (`0.4%`) |
| `CAST(...)` expressions | `145` (`29.0%`) | `11` (`2.2%`) | `18` (`3.6%`) | `23` (`4.6%`) | `11` (`2.2%`) | `11` (`2.2%`) | `39` (`7.8%`) |
| `CASE` / `IIF` conditionals | `116` (`23.2%`) | `78` (`15.6%`) | `88` (`17.6%`) | `79` (`15.8%`) | `81` (`16.2%`) | `89` (`17.8%`) | `93` (`18.6%`) |
| Mean extracted query length (chars) | `371.6` | `434.1` | `358.1` | `338.6` | `244.1` | `287.7` | `251.6` |

### Key Comparative Takeaways

1. **`OmniSQL-14B` vs. `Arctic-Text2SQL-R1-7B` split the headline leads:** `seeklhy/OmniSQL-14B` takes the top `SQL-BLEU` (`0.3703` vs `0.3620`, `+0.0083`), ties `Arctic-Text2SQL-R1-7B` on `Exact Match Accuracy` (`2.4%`, `12/500`), posts the highest `order` F1 (`0.149` vs `0.148`), records the only non-zero `cte` F1 (`0.007`, emitting `WITH` CTEs on `26.6%` / `133` queries vs `30.0%` in gold SQL), and finishes with `0` truncated completions. `Snowflake/Arctic-Text2SQL-R1-7B` leads `Valid SQL Rate` (`96.0%`, `480/500` vs `91.8%`, `459/500` for `OmniSQL-14B`, `+4.2 pp`), `Parsed Queries` (`99.2%`, `496/500`), and most `Component Matching` F1 clauses (`select` `0.343`, `where` `0.153`, `where(no OP)` `0.202`, `group(no Having)` `0.486`, `group` `0.355`, `and/or` `0.680`, `keywords` `0.299`). `Qwen/Qwen2.5-Coder-7B-Instruct` ranks third on `SQL-BLEU` (`0.2880`) ahead of `FINER-SQL-3B-v2` (`0.2646`), `Qwen/Qwen2.5-Coder-3B-Instruct` (`0.2130`), and `XiYanSQL-3B` (`0.1807`), but trails specialized 3B models on `Valid SQL Rate` (`72.0%` vs `84.2%` for `FINER-SQL-3B` and `73.6%` for `XiYanSQL-3B`).
2. **`Exact Match Accuracy` & difficulty slices:** `OmniSQL-14B` and `Arctic-Text2SQL-R1-7B` both reach `2.4%` (`12/500`), double `Qwen2.5-Coder-7B`, `FINER-SQL-3B`, and `Qwen2.5-Coder-3B` (`1.2%`, `6/500` each) and triple `XiYanSQL-3B` (`0.8%`, `4/500`), with `reference_parse_success_rate = 1.0` (`500/500` gold queries decomposed across all six runs). On `simple` (`8` rows), `OmniSQL-14B` reaches `0.5981` `SQL-BLEU`, `100.0%` valid SQL, and `37.5%` (`3/8`) exact match; on `challenging` (`460` rows, `92%` of the split), `OmniSQL-14B` leads `SQL-BLEU` (`0.3694` vs `0.3614`) while `Arctic-Text2SQL-R1-7B` leads valid SQL (`95.7%`, `440/460` vs `91.3%`, `420/460`). Note that `bird_omnisql_14b.jsonl`, `bird_arctic_text2sql_r1_7b.jsonl`, and `bird_qwen_7b.jsonl` apply DDL `foreign_keys` equivalence collapse (`foreign_keys_applied_count == 500`), whereas the older `v0.0.1` 3B JSONL logs predate DDL `foreign_keys` extraction (`foreign_keys_applied_count == 0`).
3. **Error reduction and 6-way agreement:** `Arctic-Text2SQL-R1-7B` has the fewest `unknown_column` failures (`16`, `0` `unknown_table`, `4` `syntax_error`), followed by `OmniSQL-14B` (`35` `unknown_column`, `1` `unknown_table`, `5` `syntax_error`), `FINER-SQL-3B` (`67`), `Qwen2.5-Coder-7B` (`107`), `XiYanSQL-3B` (`121`), and `Qwen2.5-Coder-3B` (`184`). Across all `500` questions, `182` (`36.4%`) pass for all six models, `4` (`0.8%`) fail for all six, and unique passes are `9` for `Arctic-Text2SQL-R1-7B`, `3` for `OmniSQL-14B`, `2` for `FINER-SQL-3B`, `1` for `XiYanSQL-3B`, and `0` each for `Qwen2.5-Coder-7B` and `Qwen2.5-Coder-3B`. Head-to-head on `Valid SQL Rate`, `OmniSQL-14B` trails `Arctic-Text2SQL-R1-7B` `13` to `34` (`446` both valid), while leading `Qwen2.5-Coder-7B` `110` to `11` (`349` both), `FINER-SQL-3B` `57` to `19` (`402` both), `Qwen2.5-Coder-3B` `182` to `4` (`277` both), and `XiYanSQL-3B` `107` to `16` (`352` both). On per-example `SQL-BLEU`, `OmniSQL-14B` holds the sole top score on `140` questions (`28.0%`), followed by `Arctic-Text2SQL-R1-7B` (`121`, `24.2%`), `Qwen2.5-Coder-7B` (`62`, `12.4%`), `XiYanSQL-3B` (`54`, `10.8%`), `FINER-SQL-3B` (`48`, `9.6%`), `Qwen2.5-Coder-3B` (`44`, `8.8%`), and `31` ties (`6.2%`).
4. **Length alignment and alias habits drive `SQL-BLEU`:** `FINER-SQL-3B` (`0.782 / 0.551 / 0.397 / 0.283`) and `Arctic-Text2SQL-R1-7B` (`0.754 / 0.530 / 0.384 / 0.278`) post higher unigram–4-gram precisions than `OmniSQL-14B` (`0.704 / 0.482 / 0.347 / 0.249`), yet `OmniSQL-14B` reaches the top `SQL-BLEU` (`0.3703`) because its `length_ratio` (`0.900`, `brevity_penalty` `0.895`, mean `434.1` chars vs `371.6` gold) avoids the steeper brevity penalty incurred by `Arctic-Text2SQL-R1-7B` (`0.815` / `0.797`), `Qwen2.5-Coder-7B` (`0.756` / `0.725`), and `FINER-SQL-3B` (`0.636` / `0.564`). Both `OmniSQL-14B` (`0.4%`) and `Arctic-Text2SQL-R1-7B` (`1.0%`) rarely emit synthetic `T1`/`T2` aliases compared with `Qwen2.5-Coder-3B` (`57.2%`) and `XiYanSQL-3B` (`85.4%`).
5. **Truncated completions and wildcards:** `OmniSQL-14B` completes all `500` rows with `0` truncations and `0.0%` wildcards (`0/495`); only `Qwen2.5-Coder-7B` emits any `SELECT *` wildcards (`0.4%`, `2/483`). Among truncated completions in the other runs, `7` of `9` for `Arctic-Text2SQL-R1-7B`, `4` of `4` for `FINER-SQL-3B`, and `1` of `3` for `Qwen2.5-Coder-7B` still extract to valid SQL via `extract_fenced_or_last_sql`.
6. **Metric complementarity:** `Valid SQL Rate`, `SQL-BLEU`, `ComponentMatching`, and `ExactMatching` capture orthogonal signals—schema grounding vs. AST token overlap vs. per-clause F1 vs. whole-query structural equivalence—and complement execution accuracy (`EX`).

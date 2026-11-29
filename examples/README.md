# External Reference Benchmark (`examples/`)

This directory holds reference evaluation scripts for **[birdsql/bird_mini_dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)** across **SQLite**, **PostgreSQL**, and **MySQL**, isolated from `src/group_by_vibes/` so ML and Hub libraries remain outside the core runtime package.

## Subcommands

### 1. Generate Model Outputs (`generate`, requires `examples` extras)

For local laptops and Apple Silicon (16–24 GB unified RAM), use 3B models (`griffith-bigdata/FINER-SQL-3B-v2` or `Qwen/Qwen2.5-Coder-3B-Instruct`, each ~6.2 GB in `torch.bfloat16`) or `Qwen/Qwen2.5-Coder-1.5B-Instruct` (~3 GB in `torch.bfloat16`):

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

# SQL-specialized 32B model (OmniSQL-32B, GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_omnisql_32b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model seeklhy/OmniSQL-32B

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
```

Omitting `--sample-size` evaluates the full `bird_mini_dev` split (`500` rows for SQLite). You may optionally pass `--sample-size <N>` to run a deterministic stratified subset (for example, `--sample-size 100` with `--seed 42` for a faster benchmark pass, or `--sample-size 3` for a quick probe), or pass `--dialect postgres` or `--dialect mysql` for other dialects. `--model` accepts any Hugging Face repo ID or the built-in presets (`finer-sql-3b`, `qwen-3b`).

For single-item HF generation (`--backend hf`, `--batch-size 1`), each row flushes to disk immediately and logs `[i/N]` progress to `stderr`, so you can follow progress live with:

```bash
tail -f examples/logs/bird_omnisql_14b.jsonl
# or: tail -f examples/logs/bird_omnisql_32b.jsonl
# or: tail -f examples/logs/bird_arctic_text2sql_r1_7b.jsonl
# or: tail -f examples/logs/bird_qwen_7b.jsonl
# or: tail -f examples/logs/bird_finer_sql_3b.jsonl
# or: tail -f examples/logs/bird_qwen_3b.jsonl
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
  --input examples/logs/bird_omnisql_32b.jsonl \
  --output examples/logs/bird_omnisql_32b_scores.json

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
```

Omit `--output` to print the JSON report to `stdout` instead of writing a file. Scoring evaluates saved JSONL rows across `SqlBleu`, `ValidSqlRate`, `WildcardDetector`, `ComponentMatching`, `ExactMatching`, and per-`difficulty` slices using `extract_fenced_or_last_sql`.

## Saved JSONL Schema

Each row stores: `question_id`, `db_id`, `difficulty`, `dialect`, `question`, `evidence`, `schema`, `foreign_keys` (emitted on newly generated logs), `gold_sql`, `raw_completion`, `truncated`, `seed`, `model`, `extractor`, `group_by_vibes_version`, and `sqlglot_version`.

## Comparative Evaluation Report (SQLite, Full Split, n=500)

Evaluation on `birdsql/bird_mini_dev` (`sqlite`, `n = 500`): `seeklhy/OmniSQL-14B` vs. `seeklhy/OmniSQL-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct`.

### Run Metadata

* **Dataset & Split:** `birdsql/bird_mini_dev` (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases)
* **Models Compared:** `seeklhy/OmniSQL-14B` vs. `seeklhy/OmniSQL-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.1.3`, `sqlglot` `30.33.0`
* **Score Reports:** `examples/logs/bird_omnisql_14b_scores.json`, `examples/logs/bird_omnisql_32b_scores.json`, `examples/logs/bird_arctic_text2sql_r1_7b_scores.json`, `examples/logs/bird_qwen_7b_scores.json`, `examples/logs/bird_finer_sql_3b_scores.json`, `examples/logs/bird_qwen_3b_scores.json`

### Headline Comparison

| Metric | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.3703` | `0.3699` | `0.3620` | `0.2880` | `0.2646` | `0.2130` |
| **Parsed Queries (SQL-BLEU)** | `495/500` (`99.0%`) | `498/500` (`99.6%`) | `496/500` (`99.2%`) | `483/500` (`96.6%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) |
| **SQL-BLEU precisions (1 / 2 / 3 / 4)** | `0.704 / 0.482 / 0.347 / 0.249` | `0.714 / 0.493 / 0.353 / 0.253` | `0.754 / 0.530 / 0.384 / 0.278` | `0.715 / 0.474 / 0.327 / 0.225` | `0.782 / 0.551 / 0.397 / 0.283` | `0.714 / 0.447 / 0.278 / 0.171` |
| **AST Token Length (Pred / Gold)** | `40,146 / 44,616` | `39,697 / 44,829` | `36,344 / 44,598` | `33,194 / 43,882` | `28,062 / 44,147` | `28,252 / 42,364` |
| **Length Ratio / Brevity Penalty** | `0.900` / `0.895` | `0.886` / `0.879` | `0.815` / `0.797` | `0.756` / `0.725` | `0.636` / `0.564` | `0.667` / `0.607` |
| **Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)** | `0.0238 / 0.2036 / 0.3286 / 0.3543 / 0.4668 / 1.0000` | `0.0147 / 0.2154 / 0.3214 / 0.3558 / 0.4894 / 1.0000` | `0.0031 / 0.2192 / 0.3368 / 0.3656 / 0.4863 / 1.0000` | `0.0009 / 0.1429 / 0.2546 / 0.2852 / 0.3899 / 1.0000` | `0.0004 / 0.1431 / 0.2539 / 0.2874 / 0.3967 / 1.0000` | `0.0013 / 0.0948 / 0.1961 / 0.2351 / 0.3177 / 1.0000` |
| **Exact Canonical Matches (`BLEU = 1.0`)** | `1` | `1` | `1` | `1` | `1` | `1` |
| **Exact Match Accuracy** | `2.4%` (`12/500`) | `2.6%` (`13/500`) | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) |
| **Valid SQL Rate** | `91.8%` (`459/500`) | `95.4%` (`477/500`) | `96.0%` (`480/500`) | `72.0%` (`360/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.0%` (`0/495`) | `0.0%` (`0/498`) | `0.0%` (`0/496`) | `0.4%` (`2/483`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) |
| **Truncated Completions** | `0` | `0` | `9` | `3` | `4` | `1` |

### Component Matching F1

| Component | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.326` | `0.327` | `0.343` | `0.275` | `0.279` | `0.219` |
| `select(no AGG)` | `0.328` | `0.327` | `0.345` | `0.279` | `0.281` | `0.219` |
| `where` | `0.134` | `0.140` | `0.153` | `0.111` | `0.126` | `0.102` |
| `where(no OP)` | `0.194` | `0.187` | `0.202` | `0.146` | `0.155` | `0.129` |
| `group(no Having)` | `0.481` | `0.486` | `0.486` | `0.444` | `0.420` | `0.352` |
| `group` | `0.342` | `0.350` | `0.355` | `0.311` | `0.303` | `0.215` |
| `order` | `0.149` | `0.147` | `0.148` | `0.105` | `0.097` | `0.085` |
| `and/or` | `0.650` | `0.676` | `0.680` | `0.614` | `0.640` | `0.655` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.292` | `0.313` | `0.299` | `0.270` | `0.241` | `0.271` |
| `cte` | `0.007` | `0.014` | `0.000` | `0.000` | `0.000` | `0.000` |

### Breakdown by Difficulty

| Difficulty | Rows | OmniSQL-14B SQL-BLEU | OmniSQL-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | OmniSQL-14B Valid SQL | OmniSQL-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | OmniSQL-14B Exact Match | OmniSQL-32B Exact Match | Arctic-Text2SQL-R1-7B Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | FINER-SQL-3B-v2 Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 8 | `0.5981` | `0.4391` | `0.4580` | `0.3621` | `0.3549` | `0.3167` | `100.0%` (`8`) | `100.0%` (`8`) | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `87.5%` (`7`) | `37.5%` (`3`) | `12.5%` (`1`) | `25.0%` (`2`) | `12.5%` (`1`) | `12.5%` (`1`) | `25.0%` (`2`) |
| `moderate` | 32 | `0.3577` | `0.3628` | `0.3619` | `0.3345` | `0.3058` | `0.2783` | `96.9%` (`31`) | `93.8%` (`30`) | `100.0%` (`32`) | `78.1%` (`25`) | `96.9%` (`31`) | `71.9%` (`23`) | `9.4%` (`3`) | `9.4%` (`3`) | `3.1%` (`1`) | `6.2%` (`2`) | `6.2%` (`2`) | `3.1%` (`1`) |
| `challenging` | 460 | `0.3694` | `0.3697` | `0.3614` | `0.2853` | `0.2619` | `0.2091` | `91.3%` (`420`) | `95.4%` (`439`) | `95.7%` (`440`) | `71.3%` (`328`) | `83.3%` (`383`) | `54.6%` (`251`) | `1.3%` (`6`) | `2.0%` (`9`) | `2.0%` (`9`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) |

### Breakdown by Database

| Database | Rows | OmniSQL-14B SQL-BLEU | OmniSQL-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | OmniSQL-14B Valid SQL | OmniSQL-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california_schools` | 49 | `0.3251` | `0.3406` | `0.3145` | `0.1991` | `0.1682` | `0.1607` | `89.8%` (`44`) | `95.9%` (`47`) | `87.8%` (`43`) | `51.0%` (`25`) | `46.9%` (`23`) | `22.4%` (`11`) |
| `card_games` | 69 | `0.3855` | `0.4080` | `0.4072` | `0.3309` | `0.3222` | `0.3005` | `94.2%` (`65`) | `95.7%` (`66`) | `100.0%` (`69`) | `78.3%` (`54`) | `92.8%` (`64`) | `66.7%` (`46`) |
| `codebase_community` | 31 | `0.3492` | `0.3110` | `0.3062` | `0.2720` | `0.2364` | `0.2172` | `93.5%` (`29`) | `90.3%` (`28`) | `96.8%` (`30`) | `64.5%` (`20`) | `93.5%` (`29`) | `61.3%` (`19`) |
| `debit_card_specializing` | 14 | `0.3299` | `0.2974` | `0.3081` | `0.2134` | `0.2643` | `0.2496` | `100.0%` (`14`) | `92.9%` (`13`) | `100.0%` (`14`) | `100.0%` (`14`) | `92.9%` (`13`) | `92.9%` (`13`) |
| `european_football_2` | 31 | `0.2111` | `0.1992` | `0.2559` | `0.1265` | `0.1137` | `0.0895` | `100.0%` (`31`) | `96.8%` (`30`) | `100.0%` (`31`) | `93.5%` (`29`) | `87.1%` (`27`) | `48.4%` (`15`) |
| `financial` | 46 | `0.4126` | `0.4218` | `0.3977` | `0.3511` | `0.2643` | `0.2330` | `84.8%` (`39`) | `91.3%` (`42`) | `97.8%` (`45`) | `63.0%` (`29`) | `80.4%` (`37`) | `45.7%` (`21`) |
| `formula_1` | 55 | `0.3869` | `0.3836` | `0.3936` | `0.2859` | `0.2930` | `0.1995` | `96.4%` (`53`) | `96.4%` (`53`) | `100.0%` (`55`) | `52.7%` (`29`) | `89.1%` (`49`) | `58.2%` (`32`) |
| `student_club` | 37 | `0.3511` | `0.3458` | `0.3153` | `0.2548` | `0.2635` | `0.2388` | `94.6%` (`35`) | `91.9%` (`34`) | `100.0%` (`37`) | `81.1%` (`30`) | `100.0%` (`37`) | `70.3%` (`26`) |
| `superhero` | 50 | `0.5121` | `0.4998` | `0.4797` | `0.3829` | `0.3829` | `0.2117` | `100.0%` (`50`) | `100.0%` (`50`) | `100.0%` (`50`) | `94.0%` (`47`) | `92.0%` (`46`) | `62.0%` (`31`) |
| `thrombosis_prediction` | 86 | `0.3439` | `0.3342` | `0.3413` | `0.2728` | `0.2573` | `0.2020` | `77.9%` (`67`) | `95.3%` (`82`) | `86.0%` (`74`) | `66.3%` (`57`) | `75.6%` (`65`) | `55.8%` (`48`) |
| `toxicology` | 32 | `0.4107` | `0.4242` | `0.3677` | `0.3678` | `0.3384` | `0.2639` | `100.0%` (`32`) | `100.0%` (`32`) | `100.0%` (`32`) | `81.2%` (`26`) | `96.9%` (`31`) | `59.4%` (`19`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `unknown_column` | `35` | `21` | `16` | `107` | `67` | `184` |
| `syntax_error` | `5` | `1` | `4` | `16` | `5` | `19` |
| `unknown_table` | `1` | `0` | `0` | `16` | `7` | `13` |
| `multi_statement` | `0` | `1` | `0` | `1` | `0` | `3` |
| `extraction_failed` | `0` | `0` | `0` | `0` | `0` | `0` |
| `extraction_error` | `0` | `0` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `0` | `0` | `0` |
| `command_fallback` | `0` | `0` | `0` | `0` | `0` | `0` |

### SQL Style & Structural Patterns (`n = 500`)

| Pattern | Gold SQL | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1`/`T2` table aliases | `93` (`18.6%`) | `2` (`0.4%`) | `3` (`0.6%`) | `5` (`1.0%`) | `94` (`18.8%`) | `0` (`0.0%`) | `286` (`57.2%`) |
| Explicit `INNER JOIN` | `129` (`25.8%`) | `56` (`11.2%`) | `56` (`11.2%`) | `116` (`23.2%`) | `12` (`2.4%`) | `0` (`0.0%`) | `36` (`7.2%`) |
| `WITH` CTEs | `150` (`30.0%`) | `133` (`26.6%`) | `117` (`23.4%`) | `59` (`11.8%`) | `27` (`5.4%`) | `1` (`0.2%`) | `3` (`0.6%`) |
| `CAST(...)` expressions | `145` (`29.0%`) | `11` (`2.2%`) | `27` (`5.4%`) | `18` (`3.6%`) | `23` (`4.6%`) | `11` (`2.2%`) | `11` (`2.2%`) |
| `CASE` / `IIF` conditionals | `116` (`23.2%`) | `78` (`15.6%`) | `81` (`16.2%`) | `88` (`17.6%`) | `79` (`15.8%`) | `81` (`16.2%`) | `89` (`17.8%`) |
| Mean extracted query length (chars) | `371.6` | `434.1` | `419.9` | `358.1` | `338.6` | `244.1` | `287.7` |

### Key Comparative Takeaways

1. **`OmniSQL` models claim the top two `SQL-BLEU` ranks, while `OmniSQL-32B` achieves the highest `Exact Match Accuracy` (`2.6%`):** Across the identical `500` SQLite questions, `seeklhy/OmniSQL-14B` leads overall `SQL-BLEU` (`0.3703`), followed closely by `seeklhy/OmniSQL-32B` (`0.3699`), both ahead of `Snowflake/Arctic-Text2SQL-R1-7B` (`0.3620`), `Qwen/Qwen2.5-Coder-7B-Instruct` (`0.2880`), `griffith-bigdata/FINER-SQL-3B-v2` (`0.2646`), and `Qwen/Qwen2.5-Coder-3B-Instruct` (`0.2130`). Scaling `OmniSQL` from `14B` to `32B` lifts `Valid SQL Rate` from `91.8%` (`459/500`) to `95.4%` (`477/500`, `+3.6 pp`), parses `498/500` queries (`99.6%`), increases `Exact Match Accuracy` to a benchmark-leading `2.6%` (`13/500`), doubles `cte` F1 from `0.007` to `0.014`, and increases `keywords` F1 to `0.313` (vs `0.299` for `Arctic-Text2SQL-R1-7B`). Both `OmniSQL-14B` and `OmniSQL-32B` finish with `0` truncated completions and `0.0%` wildcards.
2. **`Exact Match Accuracy` stays low (`1.2%`–`2.6%`) across model scales:** `OmniSQL-32B` achieves the top mark at `2.6%` (`13/500`), followed by `OmniSQL-14B` and `Arctic-Text2SQL-R1-7B` at `2.4%` (`12/500` each), and `1.2%` (`6/500`) across `Qwen2.5-Coder-7B`, `FINER-SQL-3B`, and `Qwen2.5-Coder-3B`, with `reference_parse_success_rate = 1.0` (`500/500` gold queries decomposed across all six runs). On `simple` (`8` rows), `OmniSQL-14B` posts `0.5981` `SQL-BLEU` and `37.5%` (`3/8`) exact match; on `challenging` (`460` rows, `92%` of the split), `OmniSQL-14B` leads `SQL-BLEU` (`0.3694`), followed by `OmniSQL-32B` (`0.3692`) and `Arctic-Text2SQL-R1-7B` (`0.3614`), while `Arctic-Text2SQL-R1-7B` maintains a slight lead on valid SQL (`95.7%`, `440/460` vs `95.4%`, `439/460` for `OmniSQL-32B`). Note that `bird_omnisql_14b.jsonl`, `bird_omnisql_32b.jsonl`, `bird_arctic_text2sql_r1_7b.jsonl`, and `bird_qwen_7b.jsonl` apply DDL `foreign_keys` equivalence collapse (`foreign_keys_applied_count == 500`), whereas older `v0.0.1` 3B JSONL logs predate DDL `foreign_keys` extraction (`foreign_keys_applied_count == 0`).
3. **Error reduction and 6-way agreement:** `Arctic-Text2SQL-R1-7B` records the fewest total failures (`20`: `16` `unknown_column`, `0` `unknown_table`, `4` `syntax_error`), closely followed by `OmniSQL-32B` (`23`: `20` `unknown_column`, `1` `unknown_table`, `2` `syntax_error`), `OmniSQL-14B` (`41`), `FINER-SQL-3B` (`79`), `Qwen2.5-Coder-7B` (`140`), and `Qwen2.5-Coder-3B` (`219`). Across all `500` questions, `207` (`41.4%`) pass for all six models, `0` (`0.0%`) fail for all six, and unique passes are `5` for `OmniSQL-32B`, `3` for `Arctic-Text2SQL-R1-7B`, `1` for `FINER-SQL-3B`, and `0` each for `OmniSQL-14B`, `Qwen2.5-Coder-7B`, and `Qwen2.5-Coder-3B`. Head-to-head on `Valid SQL Rate`, `OmniSQL-32B` beats `OmniSQL-14B` `32` to `14` (`445` both valid). On per-example `SQL-BLEU`, `OmniSQL-32B` holds the sole top score on `106` questions (`21.2%`), followed by `Arctic-Text2SQL-R1-7B` (`93`, `18.6%`), `OmniSQL-14B` (`87`, `17.4%`), `Qwen2.5-Coder-7B` (`60`, `12.0%`), `Qwen2.5-Coder-3B` (`57`, `11.4%`), `FINER-SQL-3B` (`47`, `9.4%`), and `50` ties (`10.0%`).
4. **Length alignment and structural habits drive `SQL-BLEU`:** `FINER-SQL-3B` (`0.782 / 0.551 / 0.397 / 0.283`) and `Arctic-Text2SQL-R1-7B` (`0.754 / 0.530 / 0.384 / 0.278`) post higher unigram–4-gram precisions than `OmniSQL-32B` (`0.714 / 0.493 / 0.353 / 0.253`), yet `OmniSQL-14B` and `OmniSQL-32B` achieve the top `SQL-BLEU` scores (`0.3703` and `0.3699`) because their length ratios (`0.900` and `0.886`, brevity penalties `0.895` and `0.879`, mean lengths `434.1` and `419.9` chars vs `371.6` gold) avoid the steeper brevity penalty incurred by `Arctic-Text2SQL-R1-7B` (`0.815` / `0.797`), `Qwen2.5-Coder-7B` (`0.756` / `0.725`), and `FINER-SQL-3B` (`0.636` / `0.564`). Both `OmniSQL-14B` (`0.4%`) and `OmniSQL-32B` (`0.6%`) rarely emit synthetic `T1`/`T2` aliases compared with `Qwen2.5-Coder-3B` (`57.2%`).
5. **Truncated completions and wildcards:** Both `OmniSQL-14B` and `OmniSQL-32B` complete all `500` rows with `0` truncations and `0.0%` wildcards (`0/495` and `0/498`); only `Qwen2.5-Coder-7B` emits any `SELECT *` wildcards (`0.4%`, `2/483`). Among truncated completions in the other runs, `7` of `9` for `Arctic-Text2SQL-R1-7B`, `4` of `4` for `FINER-SQL-3B`, and `1` of `3` for `Qwen2.5-Coder-7B` still extract to valid SQL via `extract_fenced_or_last_sql`.
6. **Metric complementarity:** `Valid SQL Rate`, `SQL-BLEU`, `ComponentMatching`, and `ExactMatching` capture orthogonal signals—schema grounding vs. AST token overlap vs. per-clause F1 vs. whole-query structural equivalence—and complement execution accuracy (`EX`).

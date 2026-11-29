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

# Baseline coding 7B model (GPU/vLLM)
uv run python examples/bird_eval.py generate \
  --output examples/logs/bird_qwen_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Qwen/Qwen2.5-Coder-7B-Instruct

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
# or: tail -f examples/logs/bird_qwen_7b.jsonl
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
  --input examples/logs/bird_qwen_7b.jsonl \
  --output examples/logs/bird_qwen_7b_scores.json

uv run python examples/bird_eval.py score \
  --input examples/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --output examples/logs/bird_arctic_text2sql_r1_7b_scores.json
```

Omit `--output` to print the JSON report to `stdout` instead of writing a file. Scoring evaluates saved JSONL rows across `SqlBleu`, `ValidSqlRate`, `WildcardDetector`, `ComponentMatching`, `ExactMatching`, and per-`difficulty` slices using `extract_fenced_or_last_sql`.

## Saved JSONL Schema

Each row stores: `question_id`, `db_id`, `difficulty`, `dialect`, `question`, `evidence`, `schema`, `foreign_keys` (emitted on newly generated logs), `gold_sql`, `raw_completion`, `truncated`, `seed`, `model`, `extractor`, `group_by_vibes_version`, and `sqlglot_version`.

## Comparative Evaluation Report (SQLite, Full Split, n=500)

Evaluation on `birdsql/bird_mini_dev` (`sqlite`, `n = 500`): `Snowflake/Arctic-Text2SQL-R1-7B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`.

### Run Metadata

* **Dataset & Split:** `birdsql/bird_mini_dev` (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases)
* **Models Compared:** `Snowflake/Arctic-Text2SQL-R1-7B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `XGenerationLab/XiYanSQL-QwenCoder-3B-2504`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.1.3`, `sqlglot` `30.33.0`
* **Score Reports:** `examples/logs/bird_arctic_text2sql_r1_7b_scores.json`, `examples/logs/bird_finer_sql_3b_scores.json`, `examples/logs/bird_qwen_3b_scores.json`, `examples/logs/bird_qwen_7b_scores.json`, `examples/logs/bird_xiyansql_3b_scores.json`

### Headline Comparison

| Metric | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.3620` | `0.2646` | `0.2130` | `0.2880` | `0.1807` |
| **Parsed Queries (SQL-BLEU)** | `496/500` (`99.2%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) | `483/500` (`96.6%`) | `494/500` (`98.8%`) |
| **SQL-BLEU precisions (1 / 2 / 3 / 4)** | `0.754 / 0.530 / 0.384 / 0.278` | `0.782 / 0.551 / 0.397 / 0.283` | `0.714 / 0.447 / 0.278 / 0.171` | `0.715 / 0.474 / 0.327 / 0.225` | `0.677 / 0.398 / 0.230 / 0.129` |
| **AST Token Length (Pred / Gold)** | `36,344 / 44,598` | `28,062 / 44,147` | `28,252 / 42,364` | `33,194 / 43,882` | `29,311 / 44,071` |
| **Length Ratio / Brevity Penalty** | `0.815` / `0.797` | `0.636` / `0.564` | `0.667` / `0.607` | `0.756` / `0.725` | `0.665` / `0.604` |
| **Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)** | `0.0031 / 0.2192 / 0.3368 / 0.3656 / 0.4863 / 1.0000` | `0.0004 / 0.1431 / 0.2539 / 0.2874 / 0.3967 / 1.0000` | `0.0013 / 0.0948 / 0.1961 / 0.2351 / 0.3177 / 1.0000` | `0.0009 / 0.1429 / 0.2546 / 0.2852 / 0.3899 / 1.0000` | `0.0004 / 0.0895 / 0.1640 / 0.2074 / 0.2695 / 1.0000` |
| **Exact Canonical Matches (`BLEU = 1.0`)** | `1` | `1` | `1` | `1` | `1` |
| **Exact Match Accuracy** | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) | `0.8%` (`4/500`) |
| **Valid SQL Rate** | `96.0%` (`480/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) | `72.0%` (`360/500`) | `73.6%` (`368/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.0%` (`0/496`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) | `0.4%` (`2/483`) | `0.0%` (`0/494`) |
| **Truncated Completions** | `9` | `4` | `1` | `3` | `2` |

### Component Matching F1

| Component | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.343` | `0.279` | `0.219` | `0.275` | `0.245` |
| `select(no AGG)` | `0.345` | `0.281` | `0.219` | `0.279` | `0.254` |
| `where` | `0.153` | `0.126` | `0.102` | `0.111` | `0.097` |
| `where(no OP)` | `0.202` | `0.155` | `0.129` | `0.146` | `0.121` |
| `group(no Having)` | `0.486` | `0.420` | `0.352` | `0.444` | `0.389` |
| `group` | `0.355` | `0.303` | `0.215` | `0.311` | `0.253` |
| `order` | `0.148` | `0.097` | `0.085` | `0.105` | `0.092` |
| `and/or` | `0.680` | `0.640` | `0.655` | `0.614` | `0.612` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.299` | `0.241` | `0.271` | `0.270` | `0.247` |
| `cte` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

### Breakdown by Difficulty

| Difficulty | Rows | Arctic-Text2SQL-R1-7B SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | XiYanSQL-QwenCoder-3B-2504 SQL-BLEU | Arctic-Text2SQL-R1-7B Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | XiYanSQL-QwenCoder-3B-2504 Valid SQL | Arctic-Text2SQL-R1-7B Exact Match | FINER-SQL-3B-v2 Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | XiYanSQL-QwenCoder-3B-2504 Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 8 | `0.4580` | `0.3549` | `0.3167` | `0.3621` | `0.2906` | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `87.5%` (`7`) | `100.0%` (`8`) | `25.0%` (`2`) | `12.5%` (`1`) | `25.0%` (`2`) | `12.5%` (`1`) | `12.5%` (`1`) |
| `moderate` | 32 | `0.3619` | `0.3058` | `0.2783` | `0.3345` | `0.2526` | `100.0%` (`32`) | `96.9%` (`31`) | `71.9%` (`23`) | `78.1%` (`25`) | `87.5%` (`28`) | `3.1%` (`1`) | `6.2%` (`2`) | `3.1%` (`1`) | `6.2%` (`2`) | `0.0%` (`0`) |
| `challenging` | 460 | `0.3614` | `0.2619` | `0.2091` | `0.2853` | `0.1765` | `95.7%` (`440`) | `83.3%` (`383`) | `54.6%` (`251`) | `71.3%` (`328`) | `72.2%` (`332`) | `2.0%` (`9`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) | `0.7%` (`3`) |

### Breakdown by Database

| Database | Rows | Arctic-Text2SQL-R1-7B SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | XiYanSQL-QwenCoder-3B-2504 SQL-BLEU | Arctic-Text2SQL-R1-7B Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | XiYanSQL-QwenCoder-3B-2504 Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california_schools` | 49 | `0.3145` | `0.1682` | `0.1607` | `0.1991` | `0.1416` | `87.8%` (`43`) | `46.9%` (`23`) | `22.4%` (`11`) | `51.0%` (`25`) | `55.1%` (`27`) |
| `card_games` | 69 | `0.4072` | `0.3222` | `0.3005` | `0.3309` | `0.2157` | `100.0%` (`69`) | `92.8%` (`64`) | `66.7%` (`46`) | `78.3%` (`54`) | `85.5%` (`59`) |
| `codebase_community` | 31 | `0.3062` | `0.2364` | `0.2172` | `0.2720` | `0.1852` | `96.8%` (`30`) | `93.5%` (`29`) | `61.3%` (`19`) | `64.5%` (`20`) | `80.6%` (`25`) |
| `debit_card_specializing` | 14 | `0.3081` | `0.2643` | `0.2496` | `0.2134` | `0.2123` | `100.0%` (`14`) | `92.9%` (`13`) | `92.9%` (`13`) | `100.0%` (`14`) | `85.7%` (`12`) |
| `european_football_2` | 31 | `0.2559` | `0.1137` | `0.0895` | `0.1265` | `0.1042` | `100.0%` (`31`) | `87.1%` (`27`) | `48.4%` (`15`) | `93.5%` (`29`) | `71.0%` (`22`) |
| `financial` | 46 | `0.3977` | `0.2643` | `0.2330` | `0.3511` | `0.1843` | `97.8%` (`45`) | `80.4%` (`37`) | `45.7%` (`21`) | `63.0%` (`29`) | `54.3%` (`25`) |
| `formula_1` | 55 | `0.3936` | `0.2930` | `0.1995` | `0.2859` | `0.1492` | `100.0%` (`55`) | `89.1%` (`49`) | `58.2%` (`32`) | `52.7%` (`29`) | `78.2%` (`43`) |
| `student_club` | 37 | `0.3153` | `0.2635` | `0.2388` | `0.2548` | `0.1523` | `100.0%` (`37`) | `100.0%` (`37`) | `70.3%` (`26`) | `81.1%` (`30`) | `64.9%` (`24`) |
| `superhero` | 50 | `0.4797` | `0.3829` | `0.2117` | `0.3829` | `0.2396` | `100.0%` (`50`) | `92.0%` (`46`) | `62.0%` (`31`) | `94.0%` (`47`) | `92.0%` (`46`) |
| `thrombosis_prediction` | 86 | `0.3413` | `0.2573` | `0.2020` | `0.2728` | `0.1891` | `86.0%` (`74`) | `75.6%` (`65`) | `55.8%` (`48`) | `66.3%` (`57`) | `69.8%` (`60`) |
| `toxicology` | 32 | `0.3677` | `0.3384` | `0.2639` | `0.3678` | `0.2376` | `100.0%` (`32`) | `96.9%` (`31`) | `59.4%` (`19`) | `81.2%` (`26`) | `78.1%` (`25`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unknown_column` | `16` | `67` | `184` | `107` | `121` |
| `syntax_error` | `4` | `5` | `19` | `16` | `5` |
| `unknown_table` | `0` | `7` | `13` | `16` | `5` |
| `multi_statement` | `0` | `0` | `3` | `1` | `0` |
| `extraction_failed` | `0` | `0` | `0` | `0` | `1` |
| `extraction_error` | `0` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `0` | `0` |
| `command_fallback` | `0` | `0` | `0` | `0` | `0` |

### SQL Style & Structural Patterns (`n = 500`)

| Pattern | Gold SQL | `Snowflake/Arctic-Text2SQL-R1-7B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `XGenerationLab/XiYanSQL-QwenCoder-3B-2504` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1`/`T2` table aliases | `93` (`18.6%`) | `5` (`1.0%`) | `0` (`0.0%`) | `286` (`57.2%`) | `94` (`18.8%`) | `427` (`85.4%`) |
| Explicit `INNER JOIN` | `129` (`25.8%`) | `116` (`23.2%`) | `0` (`0.0%`) | `36` (`7.2%`) | `12` (`2.4%`) | `348` (`69.6%`) |
| `WITH` CTEs | `150` (`30.0%`) | `59` (`11.8%`) | `1` (`0.2%`) | `3` (`0.6%`) | `27` (`5.4%`) | `2` (`0.4%`) |
| `CAST(...)` expressions | `145` (`29.0%`) | `18` (`3.6%`) | `11` (`2.2%`) | `11` (`2.2%`) | `23` (`4.6%`) | `39` (`7.8%`) |
| `CASE` / `IIF` conditionals | `116` (`23.2%`) | `88` (`17.6%`) | `81` (`16.2%`) | `89` (`17.8%`) | `79` (`15.8%`) | `93` (`18.6%`) |
| Mean extracted query length (chars) | `371.6` | `358.1` | `244.1` | `287.7` | `338.6` | `251.6` |

### Key Comparative Takeaways

1. **`Arctic-Text2SQL-R1-7B` leads every headline metric, while `Qwen2.5-Coder-7B` takes second on `SQL-BLEU` (`0.2880`) but trails specialized 3B models on `Valid SQL Rate` (`72.0%`):** Across the identical `500` SQLite questions, `Snowflake/Arctic-Text2SQL-R1-7B` leads `Valid SQL Rate` (`96.0%`, `480/500`), `SQL-BLEU` (`0.3620`), `Exact Match Accuracy` (`2.4%`, `12/500`), and every non-empty `Component Matching` F1 (`select` `0.343`, `where` `0.153`, `where(no OP)` `0.202`, `group(no Having)` `0.486`, `group` `0.355`, `order` `0.148`, `and/or` `0.680`, `keywords` `0.299`). Scaling the general coding baseline from `Qwen2.5-Coder-3B` to `Qwen2.5-Coder-7B` lifts `Valid SQL Rate` by `+15.8 pp` (`56.2%` to `72.0%`, `+79` valid queries) and `SQL-BLEU` by `+0.0750` (`0.2130` to `0.2880`), overtaking 3B `FINER-SQL` (`0.2646`) on `SQL-BLEU` and `group` F1 (`0.311` vs `0.303`). Even so, `Qwen2.5-Coder-7B` still trails 3B `FINER-SQL` (`84.2%`, `-12.2 pp`) and 3B `XiYanSQL` (`73.6%`, `-1.6 pp`) on schema validity and lags `Arctic-Text2SQL-R1-7B` by `24.0 pp`, isolating the gain from SQL-specific RL over parameter scaling alone. All five models score `0.000` F1 on `IUEN` and `cte` despite `Arctic-Text2SQL-R1-7B` emitting `WITH` CTEs on `11.8%` (`59`) and `Qwen2.5-Coder-7B` on `5.4%` (`27`) of queries (vs `30.0%` in gold SQL).
2. **`Exact Match Accuracy` stays low (`0.8%`–`2.4%`) even at `96%` valid SQL:** `Arctic-Text2SQL-R1-7B` reaches `2.4%` (`12/500`), double `FINER-SQL-3B`, `Qwen2.5-Coder-3B`, and `Qwen2.5-Coder-7B` (`1.2%`, `6/500` each) and triple `XiYanSQL-3B` (`0.8%`, `4/500`), with `reference_parse_success_rate = 1.0` (`500/500` gold queries decomposed across all five runs). By difficulty, `Arctic-Text2SQL-R1-7B` reaches `100.0%` valid SQL on `simple` (`8/8`) and `moderate` (`32/32`) and `95.7%` (`440/460`) on `challenging` (`92%` of the split), while `Qwen2.5-Coder-7B` reaches `87.5%` (`7/8`), `78.1%` (`25/32`), and `71.3%` (`328/460`). Note that `bird_arctic_text2sql_r1_7b.jsonl` and `bird_qwen_7b.jsonl` apply DDL `foreign_keys` equivalence collapse (`foreign_keys_applied_count == 500`), whereas the older `v0.0.1` 3B JSONL logs predate DDL `foreign_keys` extraction (`foreign_keys_applied_count == 0`).
3. **Error reduction and 5-way agreement:** `Arctic-Text2SQL-R1-7B` cuts `unknown_column` failures to `16` (vs `67` for `FINER-SQL-3B`, `107` for `Qwen2.5-Coder-7B`, `121` for `XiYanSQL-3B`, and `184` for `Qwen2.5-Coder-3B`) and drops `unknown_table` errors to `0` (`4` `syntax_error`), whereas `Qwen2.5-Coder-7B` still incurs `16` `unknown_table`, `16` `syntax_error`, and `1` `multi_statement` failures. Across all `500` questions, `184` (`36.8%`) pass for all five models, `7` (`1.4%`) fail for all five, and `Arctic-Text2SQL-R1-7B` uniquely passes `16` queries (`3.2%`) where the other four fail (vs `3` unique passes for `FINER-SQL-3B`, `2` each for `Qwen2.5-Coder-7B` and `XiYanSQL-3B`, and `0` for `Qwen2.5-Coder-3B`). Head-to-head on `Valid SQL Rate`, `Qwen2.5-Coder-7B` beats `Qwen2.5-Coder-3B` `135` to `56` (`225` both valid), trails `XiYanSQL-3B` `73` to `81` (`287` both valid), trails `FINER-SQL-3B` `39` to `100` (`321` both valid), and trails `Arctic-Text2SQL-R1-7B` `5` to `125` (`355` both valid). On per-example `SQL-BLEU`, `Arctic-Text2SQL-R1-7B` holds the sole top score on `209` questions (`41.8%`), followed by `Qwen2.5-Coder-7B` (`86`, `17.2%`), `FINER-SQL-3B` (`73`, `14.6%`), `Qwen2.5-Coder-3B` (`56`, `11.2%`), `XiYanSQL-3B` (`55`, `11.0%`), and `21` ties (`4.2%`).
4. **Length alignment and alias habits drive `SQL-BLEU`:** `FINER-SQL-3B` posts the highest unigram–4-gram precisions (`0.782 / 0.551 / 0.397 / 0.283`) ahead of `Arctic-Text2SQL-R1-7B` (`0.754 / 0.530 / 0.384 / 0.278`) and `Qwen2.5-Coder-7B` (`0.715 / 0.474 / 0.327 / 0.225`). However, the two 7B models emit queries averaging `358.1` and `338.6` chars (vs `371.6` gold and `244.1` for `FINER-SQL-3B`), lifting `length_ratio` to `0.815` and `0.756` (`brevity_penalty` `0.797` and `0.725` vs `0.564`). Scaling `Qwen2.5-Coder` from `3B` to `7B` also drops synthetic `T1`/`T2` aliases from `57.2%` to `18.8%` (matching `18.6%` in gold SQL).
5. **Truncated completions and wildcards:** Only `Qwen2.5-Coder-7B` emits any `SELECT *` wildcards (`0.4%`, `2/483`; `0.0%` across the other four runs). Among truncated completions, `7` of `9` for `Arctic-Text2SQL-R1-7B`, `4` of `4` for `FINER-SQL-3B`, and `1` of `3` for `Qwen2.5-Coder-7B` still extract to valid SQL via `extract_fenced_or_last_sql`.
6. **Metric complementarity:** `Valid SQL Rate`, `SQL-BLEU`, `ComponentMatching`, and `ExactMatching` capture orthogonal signals—schema grounding vs. AST token overlap vs. per-clause F1 vs. whole-query structural equivalence—and complement execution accuracy (`EX`).

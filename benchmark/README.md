# External Reference Benchmark (`benchmark/`)

This directory holds reference evaluation scripts for **[birdsql/bird_mini_dev](https://huggingface.co/datasets/birdsql/bird_mini_dev)** (`benchmark/bird_eval.py` across **SQLite**, **PostgreSQL**, and **MySQL**) and **[Spider 2.0-Lite](https://spider2-sql.github.io/)** (`benchmark/spider2_lite_eval.py` across **BigQuery**, **Snowflake**, and **SQLite** from `xlang-ai/Spider2`), isolated from `src/group_by_vibes/` so ML and Hub libraries remain outside the core runtime package.

## Subcommands

### 1. Generate Model Outputs (`generate`, requires `examples` extras)

For local laptops and Apple Silicon (16–24 GB unified RAM), use 3B models (`griffith-bigdata/FINER-SQL-3B-v2` or `Qwen/Qwen2.5-Coder-3B-Instruct`, each ~6.2 GB in `torch.bfloat16`) or `Qwen/Qwen2.5-Coder-1.5B-Instruct` (~3 GB in `torch.bfloat16`):

```bash
uv sync --extra examples

# MoE + N-gram 56.82B / 3B active model with thinking disabled (Qwen4-35B-A3B, GPU/vLLM nightly)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_qwen4_35b_a3b_no_think.jsonl \
  --dialect sqlite \
  --backend vllm \
  --dtype bfloat16 \
  --trust-remote-code \
  --language-model-only \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 128 \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --no-enable-thinking \
  --model Qwen/Qwen4-35B-A3B

# General-purpose 27B model with thinking disabled (Qwen3.8-27B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_qwen3_8_27b_no_think.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --no-enable-thinking \
  --model Qwen/Qwen3.8-27B

# Looped 26.4B / 5.4B effective active MoE model with thinking disabled (Inkling-2-Mini, GPU/vLLM nightly)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_inkling_2_mini_no_think.jsonl \
  --dialect sqlite \
  --backend vllm \
  --dtype auto \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --no-enable-thinking \
  --model thinkingmachines/Inkling-2-Mini

# Baseline coding 32B model (Qwen2.5-Coder-32B-Instruct, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_qwen_coder_32b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Qwen/Qwen2.5-Coder-32B-Instruct

# SQL-specialized 14B model (OmniSQL-14B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_omnisql_14b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model seeklhy/OmniSQL-14B

# SQL-specialized 32B model (OmniSQL-32B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_omnisql_32b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model seeklhy/OmniSQL-32B

# RL-trained reasoning SQL 7B model (Snowflake Arctic-Text2SQL-R1-7B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Snowflake/Arctic-Text2SQL-R1-7B

# Looped 4B model with thinking disabled (NVIDIA Nemotron Labs Dory 1.0-4B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_dory_4b_no_think.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --no-enable-thinking \
  --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16

# Baseline coding 7B model (GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_qwen_7b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 64 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Qwen/Qwen2.5-Coder-7B-Instruct

# Chain-of-thought coding 32B model (Snowflake Arctic-ExCoT-32B, GPU/vLLM)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_arctic_excot_32b.jsonl \
  --dialect sqlite \
  --backend vllm \
  --batch-size 32 \
  --max-model-len 8192 \
  --prefix-caching \
  --model Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B

# RL-trained SQL 3B model (FINER-SQL)
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_finer_sql_3b.jsonl \
  --dialect sqlite \
  --model griffith-bigdata/FINER-SQL-3B-v2

# Baseline coding 3B model
uv run python benchmark/bird_eval.py generate \
  --output benchmark/logs/bird_qwen_3b.jsonl \
  --dialect sqlite \
  --model Qwen/Qwen2.5-Coder-3B-Instruct
```

Omitting `--sample-size` evaluates the full `bird_mini_dev` split (`500` rows for SQLite). You may optionally pass `--sample-size <N>` to run a deterministic stratified subset (for example, `--sample-size 100` with `--seed 42` for a faster benchmark pass, or `--sample-size 3` for a quick probe), or pass `--dialect postgres` or `--dialect mysql` for other dialects. `--model` accepts any Hugging Face repo ID or the built-in presets (`finer-sql-3b`, `qwen-3b`).

For single-item HF generation (`--backend hf`, `--batch-size 1`), each row flushes to disk immediately and logs `[i/N]` progress to `stderr`, so you can follow progress live with:

```bash
tail -f benchmark/logs/bird_qwen4_35b_a3b_no_think.jsonl
# or: tail -f benchmark/logs/bird_qwen3_8_27b_no_think.jsonl
# or: tail -f benchmark/logs/bird_inkling_2_mini_no_think.jsonl
# or: tail -f benchmark/logs/bird_qwen_coder_32b.jsonl
# or: tail -f benchmark/logs/bird_omnisql_14b.jsonl
# or: tail -f benchmark/logs/bird_omnisql_32b.jsonl
# or: tail -f benchmark/logs/bird_arctic_text2sql_r1_7b.jsonl
# or: tail -f benchmark/logs/bird_dory_4b_no_think.jsonl
# or: tail -f benchmark/logs/bird_qwen_7b.jsonl
# or: tail -f benchmark/logs/bird_arctic_excot_32b.jsonl
# or: tail -f benchmark/logs/bird_finer_sql_3b.jsonl
# or: tail -f benchmark/logs/bird_qwen_3b.jsonl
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
uv run python benchmark/bird_eval.py score \
  --input benchmark/fixtures/bird_sample.jsonl \
  --output benchmark/logs/bird_sample_scores.json

# Score full or sampled model runs to JSON
uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_qwen4_35b_a3b_no_think.jsonl \
  --output benchmark/logs/bird_qwen4_35b_a3b_no_think_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_qwen3_8_27b_no_think.jsonl \
  --output benchmark/logs/bird_qwen3_8_27b_no_think_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_inkling_2_mini_no_think.jsonl \
  --output benchmark/logs/bird_inkling_2_mini_no_think_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_qwen_coder_32b.jsonl \
  --output benchmark/logs/bird_qwen_coder_32b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_omnisql_14b.jsonl \
  --output benchmark/logs/bird_omnisql_14b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_omnisql_32b.jsonl \
  --output benchmark/logs/bird_omnisql_32b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_arctic_text2sql_r1_7b.jsonl \
  --output benchmark/logs/bird_arctic_text2sql_r1_7b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_dory_4b_no_think.jsonl \
  --output benchmark/logs/bird_dory_4b_no_think_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_qwen_7b.jsonl \
  --output benchmark/logs/bird_qwen_7b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_arctic_excot_32b.jsonl \
  --output benchmark/logs/bird_arctic_excot_32b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_finer_sql_3b.jsonl \
  --output benchmark/logs/bird_finer_sql_3b_scores.json

uv run python benchmark/bird_eval.py score \
  --input benchmark/logs/bird_qwen_3b.jsonl \
  --output benchmark/logs/bird_qwen_3b_scores.json
```

Omit `--output` to print the JSON report to `stdout` instead of writing a file. Scoring evaluates saved JSONL rows across `SqlBleu`, `ValidSqlRate`, `WildcardDetector`, `ComponentMatching`, `ExactMatching`, and per-`difficulty` slices using `extract_fenced_or_last_sql`.

## Saved JSONL Schema

Each row stores: `question_id`, `db_id`, `difficulty`, `dialect`, `question`, `evidence`, `schema`, `foreign_keys` (emitted on newly generated logs), `gold_sql`, `raw_completion`, `truncated`, `seed`, `model`, `extractor`, `group_by_vibes_version`, and `sqlglot_version`.

## Model Specifications (Parameters & Safetensors Size)

Comparison of total model parameter counts (`safetensors` tensor element totals) and total `.safetensors` disk footprint on Hugging Face Hub, ordered by BIRD Mini-Dev `SQL-BLEU`:

| Model | Total Parameters | Active / Architecture | Hub Weight Precision | Safetensors Size (GB / GiB) | Shards |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` | `56.82B` | MoE (`35B` / `3B` active) + `20B` N-gram + `2B` MTP | `BF16` | `113.65 GB` (`105.84 GiB`) | `33` |
| `Qwen/Qwen3.8-27B` | `27.78B` | Dense (`27.78B`) | `BF16` | `55.56 GB` (`51.75 GiB`) | `18` |
| `thinkingmachines/Inkling-2-Mini` | `26.39B` | Looped MoE (`3.4B` base / `5.4B` eff. active) | `NVFP4` / `MXFP8` / `BF16` | `20.16 GB` (`18.78 GiB`) | `2` |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | `32.76B` | Dense (`32.76B`) | `BF16` | `65.53 GB` (`61.03 GiB`) | `14` |
| `seeklhy/OmniSQL-14B` | `14.77B` | Dense (`14.77B`) | `BF16` | `29.54 GB` (`27.51 GiB`) | `1` |
| `seeklhy/OmniSQL-32B` | `32.76B` | Dense (`32.76B`) | `BF16` | `65.53 GB` (`61.03 GiB`) | `17` |
| `Snowflake/Arctic-Text2SQL-R1-7B` | `7.62B` | Dense (`7.62B`) | `BF16` | `15.23 GB` (`14.19 GiB`) | `4` |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | `3.98B` | Looped dense (`3.98B`) | `BF16` | `7.95 GB` (`7.40 GiB`) | `1` |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `7.62B` | Dense (`7.62B`) | `BF16` | `15.23 GB` (`14.19 GiB`) | `4` |
| `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `32.76B` | Dense (`32.76B`) | `F32` (loaded `BF16`) | `131.06 GB` (`122.06 GiB`) | `29` |
| `griffith-bigdata/FINER-SQL-3B-v2` | `3.09B` | Dense (`3.09B`) | `BF16` | `6.17 GB` (`5.75 GiB`) | `2` |
| `Qwen/Qwen2.5-Coder-3B-Instruct` | `3.09B` | Dense (`3.09B`) | `BF16` | `6.17 GB` (`5.75 GiB`) | `2` |

* **Storage vs. inference units:** `GB` uses decimal bytes ($10^9$); `GiB` uses binary bytes ($2^{30}$). On `thinkingmachines/Inkling-2-Mini`, total repository `.safetensors` files span `19.53 GB` (`18.19 GiB`) in `model-00001-of-00001.safetensors` plus `0.64 GB` (`0.59 GiB`) in `mtp.safetensors`.
* **Runtime weight precision:** `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` stores `F32` tensors on Hugging Face Hub (`131.06 GB`) but is loaded in `bfloat16` (`~65.5 GB`) during vLLM inference. `Qwen/Qwen4-35B-A3B` stores `56.82B` total parameters (`113.65 GB` / `105.84 GiB` in `BF16`), with its `~20B` N-gram embedding table pinned to host CPU RAM (`~41 GB`) and `--language-model-only` placing `~65.45 GiB` of weights in GPU VRAM.

## Comparative Evaluation Report (SQLite, Full Split, n=500)

Evaluation on `birdsql/bird_mini_dev` (`sqlite`, `n = 500`): `Qwen/Qwen4-35B-A3B (thinking off)` vs. `Qwen/Qwen3.8-27B (thinking off)` vs. `thinkingmachines/Inkling-2-Mini (thinking off)` vs. `Qwen/Qwen2.5-Coder-32B-Instruct` vs. `seeklhy/OmniSQL-14B` vs. `seeklhy/OmniSQL-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct`.

### Run Metadata

* **Dataset & Split:** `birdsql/bird_mini_dev` (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases)
* **Models Compared:** `Qwen/Qwen4-35B-A3B (thinking off)` vs. `Qwen/Qwen3.8-27B (thinking off)` vs. `thinkingmachines/Inkling-2-Mini (thinking off)` vs. `Qwen/Qwen2.5-Coder-32B-Instruct` vs. `seeklhy/OmniSQL-14B` vs. `seeklhy/OmniSQL-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` vs. `griffith-bigdata/FINER-SQL-3B-v2` vs. `Qwen/Qwen2.5-Coder-3B-Instruct`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.2.5`, `sqlglot` `30.33.0`
* **Score Reports:** `benchmark/logs/bird_qwen4_35b_a3b_no_think_scores.json`, `benchmark/logs/bird_qwen3_8_27b_no_think_scores.json`, `benchmark/logs/bird_inkling_2_mini_no_think_scores.json`, `benchmark/logs/bird_qwen_coder_32b_scores.json`, `benchmark/logs/bird_omnisql_14b_scores.json`, `benchmark/logs/bird_omnisql_32b_scores.json`, `benchmark/logs/bird_arctic_text2sql_r1_7b_scores.json`, `benchmark/logs/bird_dory_4b_no_think_scores.json`, `benchmark/logs/bird_qwen_7b_scores.json`, `benchmark/logs/bird_arctic_excot_32b_scores.json`, `benchmark/logs/bird_finer_sql_3b_scores.json`, `benchmark/logs/bird_qwen_3b_scores.json`

### Headline Comparison

| Metric | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.4342` | `0.4243` | `0.4221` | `0.3776` | `0.3703` | `0.3699` | `0.3620` | `0.2906` | `0.2880` | `0.2766` | `0.2646` | `0.2130` |
| **Parsed Queries (SQL-BLEU)** | `497/500` (`99.4%`) | `497/500` (`99.4%`) | `484/500` (`96.8%`) | `493/500` (`98.6%`) | `495/500` (`99.0%`) | `498/500` (`99.6%`) | `496/500` (`99.2%`) | `447/500` (`89.4%`) | `483/500` (`96.6%`) | `500/500` (`100.0%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) |
| **SQL-BLEU precisions (1 / 2 / 3 / 4)** | `0.736 / 0.540 / 0.407 / 0.310` | `0.678 / 0.488 / 0.362 / 0.270` | `0.695 / 0.498 / 0.370 / 0.276` | `0.737 / 0.518 / 0.379 / 0.277` | `0.704 / 0.482 / 0.347 / 0.249` | `0.714 / 0.493 / 0.353 / 0.253` | `0.754 / 0.530 / 0.384 / 0.278` | `0.526 / 0.345 / 0.238 / 0.165` | `0.715 / 0.474 / 0.327 / 0.225` | `0.718 / 0.455 / 0.295 / 0.191` | `0.782 / 0.551 / 0.397 / 0.283` | `0.714 / 0.447 / 0.278 / 0.171` |
| **AST Token Length (Pred / Gold)** | `41,098 / 44,639` | `45,779 / 44,805` | `42,006 / 43,135` | `37,525 / 43,884` | `40,146 / 44,616` | `39,697 / 44,829` | `36,344 / 44,598` | `49,667 / 39,756` | `33,194 / 43,882` | `34,939 / 44,944` | `28,062 / 44,147` | `28,252 / 42,364` |
| **Length Ratio / Brevity Penalty** | `0.921` / `0.917` | `1.022` / `1.000` | `0.974` / `0.973` | `0.855` / `0.844` | `0.900` / `0.895` | `0.886` / `0.879` | `0.815` / `0.797` | `1.249` / `1.000` | `0.756` / `0.725` | `0.777` / `0.751` | `0.636` / `0.564` | `0.667` / `0.607` |
| **Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)** | `0.0004 / 0.2613 / 0.3965 / 0.4140 / 0.5496 / 1.0000` | `0.0071 / 0.2587 / 0.3754 / 0.4033 / 0.5342 / 0.9507` | `0.0210 / 0.2470 / 0.3763 / 0.3969 / 0.5306 / 1.0000` | `0.0122 / 0.2207 / 0.3361 / 0.3655 / 0.4999 / 1.0000` | `0.0238 / 0.2036 / 0.3286 / 0.3543 / 0.4668 / 1.0000` | `0.0147 / 0.2154 / 0.3214 / 0.3558 / 0.4894 / 1.0000` | `0.0031 / 0.2192 / 0.3368 / 0.3656 / 0.4863 / 1.0000` | `0.0039 / 0.1696 / 0.2692 / 0.3050 / 0.4186 / 0.8884` | `0.0009 / 0.1429 / 0.2546 / 0.2852 / 0.3899 / 1.0000` | `0.0013 / 0.1448 / 0.2460 / 0.2697 / 0.3536 / 0.8985` | `0.0004 / 0.1431 / 0.2539 / 0.2874 / 0.3967 / 1.0000` | `0.0013 / 0.0948 / 0.1961 / 0.2351 / 0.3177 / 1.0000` |
| **Exact Canonical Matches (`BLEU = 1.0`)** | `3` | `0` | `4` | `1` | `1` | `1` | `1` | `0` | `1` | `0` | `1` | `1` |
| **Exact Match Accuracy** | `4.2%` (`21/500`) | `3.0%` (`15/500`) | `3.8%` (`19/500`) | `3.0%` (`15/500`) | `2.4%` (`12/500`) | `2.6%` (`13/500`) | `2.4%` (`12/500`) | `1.4%` (`7/500`) | `1.2%` (`6/500`) | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) |
| **Valid SQL Rate** | `95.4%` (`477/500`) | `96.6%` (`483/500`) | `91.6%` (`458/500`) | `90.4%` (`452/500`) | `91.8%` (`459/500`) | `95.4%` (`477/500`) | `96.0%` (`480/500`) | `74.4%` (`372/500`) | `72.0%` (`360/500`) | `93.8%` (`469/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.2%` (`1/497`) | `0.2%` (`1/497`) | `0.8%` (`4/484`) | `0.2%` (`1/493`) | `0.0%` (`0/495`) | `0.0%` (`0/498`) | `0.0%` (`0/496`) | `0.9%` (`4/447`) | `0.4%` (`2/483`) | `0.8%` (`4/500`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) |
| **Truncated Completions** | `2` | `0` | `2` | `4` | `0` | `0` | `9` | `20` | `3` | `0` | `4` | `1` |

### Component Matching F1

| Component | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.401` | `0.385` | `0.374` | `0.356` | `0.326` | `0.327` | `0.343` | `0.247` | `0.275` | `0.344` | `0.279` | `0.219` |
| `select(no AGG)` | `0.403` | `0.387` | `0.374` | `0.356` | `0.328` | `0.327` | `0.345` | `0.249` | `0.279` | `0.348` | `0.281` | `0.219` |
| `where` | `0.187` | `0.159` | `0.154` | `0.149` | `0.134` | `0.140` | `0.153` | `0.073` | `0.111` | `0.129` | `0.126` | `0.102` |
| `where(no OP)` | `0.254` | `0.235` | `0.209` | `0.197` | `0.194` | `0.187` | `0.202` | `0.114` | `0.146` | `0.159` | `0.155` | `0.129` |
| `group(no Having)` | `0.556` | `0.621` | `0.536` | `0.495` | `0.481` | `0.486` | `0.486` | `0.269` | `0.444` | `0.420` | `0.420` | `0.352` |
| `group` | `0.398` | `0.482` | `0.402` | `0.392` | `0.342` | `0.350` | `0.355` | `0.107` | `0.311` | `0.283` | `0.303` | `0.215` |
| `order` | `0.163` | `0.189` | `0.213` | `0.195` | `0.149` | `0.147` | `0.148` | `0.090` | `0.105` | `0.132` | `0.097` | `0.085` |
| `and/or` | `0.706` | `0.717` | `0.677` | `0.672` | `0.650` | `0.676` | `0.680` | `0.642` | `0.614` | `0.659` | `0.640` | `0.655` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.287` | `0.319` | `0.291` | `0.312` | `0.292` | `0.313` | `0.299` | `0.235` | `0.270` | `0.268` | `0.241` | `0.271` |
| `cte` | `0.012` | `0.000` | `0.007` | `0.000` | `0.007` | `0.014` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

### Breakdown by Difficulty

| Difficulty | Rows | Qwen4-35B-A3B (thinking off) SQL-BLEU | Qwen3.8-27B (thinking off) SQL-BLEU | Inkling-2-Mini (thinking off) SQL-BLEU | Qwen2.5-Coder-32B-Instruct SQL-BLEU | OmniSQL-14B SQL-BLEU | OmniSQL-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | Qwen-2.5-coder-Arctic-ExCoT-32B SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | Qwen4-35B-A3B (thinking off) Valid SQL | Qwen3.8-27B (thinking off) Valid SQL | Inkling-2-Mini (thinking off) Valid SQL | Qwen2.5-Coder-32B-Instruct Valid SQL | OmniSQL-14B Valid SQL | OmniSQL-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | Qwen-2.5-coder-Arctic-ExCoT-32B Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | Qwen4-35B-A3B (thinking off) Exact Match | Qwen3.8-27B (thinking off) Exact Match | Inkling-2-Mini (thinking off) Exact Match | Qwen2.5-Coder-32B-Instruct Exact Match | OmniSQL-14B Exact Match | OmniSQL-32B Exact Match | Arctic-Text2SQL-R1-7B Exact Match | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | Qwen-2.5-coder-Arctic-ExCoT-32B Exact Match | FINER-SQL-3B-v2 Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `simple` | 8 | `0.5963` | `0.6092` | `0.6121` | `0.5095` | `0.5981` | `0.4391` | `0.4580` | `0.4187` | `0.3621` | `0.3455` | `0.3549` | `0.3167` | `100.0%` (`8`) | `100.0%` (`8`) | `100.0%` (`8`) | `87.5%` (`7`) | `100.0%` (`8`) | `100.0%` (`8`) | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `100.0%` (`8`) | `87.5%` (`7`) | `87.5%` (`7`) | `25.0%` (`2`) | `12.5%` (`1`) | `37.5%` (`3`) | `12.5%` (`1`) | `37.5%` (`3`) | `12.5%` (`1`) | `25.0%` (`2`) | `0.0%` (`0`) | `12.5%` (`1`) | `25.0%` (`2`) | `12.5%` (`1`) | `25.0%` (`2`) |
| `moderate` | 32 | `0.4026` | `0.4229` | `0.4063` | `0.3653` | `0.3577` | `0.3628` | `0.3619` | `0.3307` | `0.3345` | `0.2787` | `0.3058` | `0.2783` | `100.0%` (`32`) | `100.0%` (`32`) | `100.0%` (`32`) | `93.8%` (`30`) | `96.9%` (`31`) | `93.8%` (`30`) | `100.0%` (`32`) | `78.1%` (`25`) | `78.1%` (`25`) | `93.8%` (`30`) | `96.9%` (`31`) | `71.9%` (`23`) | `9.4%` (`3`) | `9.4%` (`3`) | `9.4%` (`3`) | `12.5%` (`4`) | `9.4%` (`3`) | `9.4%` (`3`) | `3.1%` (`1`) | `3.1%` (`1`) | `6.2%` (`2`) | `12.5%` (`4`) | `6.2%` (`2`) | `3.1%` (`1`) |
| `challenging` | 460 | `0.4345` | `0.4202` | `0.4215` | `0.3772` | `0.3694` | `0.3697` | `0.3614` | `0.2884` | `0.2853` | `0.2761` | `0.2619` | `0.2091` | `95.0%` (`437`) | `96.3%` (`443`) | `90.9%` (`418`) | `90.2%` (`415`) | `91.3%` (`420`) | `95.4%` (`439`) | `95.7%` (`440`) | `73.9%` (`340`) | `71.3%` (`328`) | `93.7%` (`431`) | `83.3%` (`383`) | `54.6%` (`251`) | `3.5%` (`16`) | `2.4%` (`11`) | `2.8%` (`13`) | `2.2%` (`10`) | `1.3%` (`6`) | `2.0%` (`9`) | `2.0%` (`9`) | `1.3%` (`6`) | `0.7%` (`3`) | `1.3%` (`6`) | `0.7%` (`3`) | `0.7%` (`3`) |

### Breakdown by Database

| Database | Rows | Qwen4-35B-A3B (thinking off) SQL-BLEU | Qwen3.8-27B (thinking off) SQL-BLEU | Inkling-2-Mini (thinking off) SQL-BLEU | Qwen2.5-Coder-32B-Instruct SQL-BLEU | OmniSQL-14B SQL-BLEU | OmniSQL-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | Qwen-2.5-coder-Arctic-ExCoT-32B SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | Qwen4-35B-A3B (thinking off) Valid SQL | Qwen3.8-27B (thinking off) Valid SQL | Inkling-2-Mini (thinking off) Valid SQL | Qwen2.5-Coder-32B-Instruct Valid SQL | OmniSQL-14B Valid SQL | OmniSQL-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | Qwen-2.5-coder-Arctic-ExCoT-32B Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `california_schools` | 49 | `0.4118` | `0.3932` | `0.4007` | `0.3709` | `0.3251` | `0.3406` | `0.3145` | `0.2310` | `0.1991` | `0.1801` | `0.1682` | `0.1607` | `95.9%` (`47`) | `93.9%` (`46`) | `71.4%` (`35`) | `83.7%` (`41`) | `89.8%` (`44`) | `95.9%` (`47`) | `87.8%` (`43`) | `49.0%` (`24`) | `51.0%` (`25`) | `93.9%` (`46`) | `46.9%` (`23`) | `22.4%` (`11`) |
| `card_games` | 69 | `0.4553` | `0.4463` | `0.4426` | `0.4062` | `0.3855` | `0.4080` | `0.4072` | `0.2525` | `0.3309` | `0.3104` | `0.3222` | `0.3005` | `97.1%` (`67`) | `97.1%` (`67`) | `98.6%` (`68`) | `95.7%` (`66`) | `94.2%` (`65`) | `95.7%` (`66`) | `100.0%` (`69`) | `73.9%` (`51`) | `78.3%` (`54`) | `95.7%` (`66`) | `92.8%` (`64`) | `66.7%` (`46`) |
| `codebase_community` | 31 | `0.3223` | `0.3666` | `0.3720` | `0.3081` | `0.3492` | `0.3110` | `0.3062` | `0.2417` | `0.2720` | `0.2057` | `0.2364` | `0.2172` | `100.0%` (`31`) | `100.0%` (`31`) | `100.0%` (`31`) | `80.6%` (`25`) | `93.5%` (`29`) | `90.3%` (`28`) | `96.8%` (`30`) | `90.3%` (`28`) | `64.5%` (`20`) | `93.5%` (`29`) | `93.5%` (`29`) | `61.3%` (`19`) |
| `debit_card_specializing` | 14 | `0.3909` | `0.3822` | `0.3223` | `0.3087` | `0.3299` | `0.2974` | `0.3081` | `0.3002` | `0.2134` | `0.2471` | `0.2643` | `0.2496` | `100.0%` (`14`) | `100.0%` (`14`) | `100.0%` (`14`) | `100.0%` (`14`) | `100.0%` (`14`) | `92.9%` (`13`) | `100.0%` (`14`) | `85.7%` (`12`) | `100.0%` (`14`) | `100.0%` (`14`) | `92.9%` (`13`) | `92.9%` (`13`) |
| `european_football_2` | 31 | `0.3715` | `0.2335` | `0.2483` | `0.2628` | `0.2111` | `0.1992` | `0.2559` | `0.1558` | `0.1265` | `0.2168` | `0.1137` | `0.0895` | `96.8%` (`30`) | `96.8%` (`30`) | `100.0%` (`31`) | `90.3%` (`28`) | `100.0%` (`31`) | `96.8%` (`30`) | `100.0%` (`31`) | `83.9%` (`26`) | `93.5%` (`29`) | `100.0%` (`31`) | `87.1%` (`27`) | `48.4%` (`15`) |
| `financial` | 46 | `0.4411` | `0.4533` | `0.4327` | `0.4224` | `0.4126` | `0.4218` | `0.3977` | `0.3346` | `0.3511` | `0.3490` | `0.2643` | `0.2330` | `95.7%` (`44`) | `93.5%` (`43`) | `100.0%` (`46`) | `84.8%` (`39`) | `84.8%` (`39`) | `91.3%` (`42`) | `97.8%` (`45`) | `80.4%` (`37`) | `63.0%` (`29`) | `89.1%` (`41`) | `80.4%` (`37`) | `45.7%` (`21`) |
| `formula_1` | 55 | `0.4586` | `0.4192` | `0.4015` | `0.4119` | `0.3869` | `0.3836` | `0.3936` | `0.2677` | `0.2859` | `0.2901` | `0.2930` | `0.1995` | `94.5%` (`52`) | `100.0%` (`55`) | `96.4%` (`53`) | `89.1%` (`49`) | `96.4%` (`53`) | `96.4%` (`53`) | `100.0%` (`55`) | `80.0%` (`44`) | `52.7%` (`29`) | `94.5%` (`52`) | `89.1%` (`49`) | `58.2%` (`32`) |
| `student_club` | 37 | `0.4191` | `0.4029` | `0.3646` | `0.3410` | `0.3511` | `0.3458` | `0.3153` | `0.3415` | `0.2548` | `0.2439` | `0.2635` | `0.2388` | `97.3%` (`36`) | `100.0%` (`37`) | `89.2%` (`33`) | `91.9%` (`34`) | `94.6%` (`35`) | `91.9%` (`34`) | `100.0%` (`37`) | `73.0%` (`27`) | `81.1%` (`30`) | `94.6%` (`35`) | `100.0%` (`37`) | `70.3%` (`26`) |
| `superhero` | 50 | `0.5113` | `0.5165` | `0.5034` | `0.4686` | `0.5121` | `0.4998` | `0.4797` | `0.4367` | `0.3829` | `0.3319` | `0.3829` | `0.2117` | `98.0%` (`49`) | `100.0%` (`50`) | `98.0%` (`49`) | `100.0%` (`50`) | `100.0%` (`50`) | `100.0%` (`50`) | `100.0%` (`50`) | `94.0%` (`47`) | `94.0%` (`47`) | `100.0%` (`50`) | `92.0%` (`46`) | `62.0%` (`31`) |
| `thrombosis_prediction` | 86 | `0.4363` | `0.4370` | `0.4341` | `0.3449` | `0.3439` | `0.3342` | `0.3413` | `0.2668` | `0.2728` | `0.2515` | `0.2573` | `0.2020` | `87.2%` (`75`) | `90.7%` (`78`) | `76.7%` (`66`) | `88.4%` (`76`) | `77.9%` (`67`) | `95.3%` (`82`) | `86.0%` (`74`) | `53.5%` (`46`) | `66.3%` (`57`) | `86.0%` (`74`) | `75.6%` (`65`) | `55.8%` (`48`) |
| `toxicology` | 32 | `0.4426` | `0.4628` | `0.4567` | `0.3865` | `0.4107` | `0.4242` | `0.3677` | `0.3779` | `0.3678` | `0.3218` | `0.3384` | `0.2639` | `100.0%` (`32`) | `100.0%` (`32`) | `100.0%` (`32`) | `93.8%` (`30`) | `100.0%` (`32`) | `100.0%` (`32`) | `100.0%` (`32`) | `93.8%` (`30`) | `81.2%` (`26`) | `96.9%` (`31`) | `96.9%` (`31`) | `59.4%` (`19`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unknown_column` | `14` | `14` | `21` | `38` | `35` | `21` | `16` | `63` | `107` | `28` | `67` | `184` |
| `syntax_error` | `3` | `3` | `16` | `7` | `5` | `1` | `4` | `47` | `16` | `0` | `5` | `19` |
| `unknown_table` | `6` | `0` | `5` | `3` | `1` | `0` | `0` | `12` | `16` | `3` | `7` | `13` |
| `multi_statement` | `0` | `0` | `0` | `0` | `0` | `1` | `0` | `6` | `1` | `0` | `0` | `3` |
| `extraction_failed` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `extraction_error` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `command_fallback` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |

### SQL Style & Structural Patterns (`n = 500`)

| Pattern | Gold SQL | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1`/`T2` table aliases | `93` (`18.6%`) | `43` (`8.6%`) | `0` (`0.0%`) | `0` (`0.0%`) | `26` (`5.2%`) | `2` (`0.4%`) | `3` (`0.6%`) | `5` (`1.0%`) | `0` (`0.0%`) | `94` (`18.8%`) | `0` (`0.0%`) | `0` (`0.0%`) | `286` (`57.2%`) |
| Explicit `INNER JOIN` | `129` (`25.8%`) | `17` (`3.4%`) | `35` (`7.0%`) | `7` (`1.4%`) | `12` (`2.4%`) | `56` (`11.2%`) | `56` (`11.2%`) | `116` (`23.2%`) | `0` (`0.0%`) | `12` (`2.4%`) | `2` (`0.4%`) | `0` (`0.0%`) | `36` (`7.2%`) |
| `WITH` CTEs | `150` (`30.0%`) | `21` (`4.2%`) | `88` (`17.6%`) | `142` (`28.4%`) | `80` (`16.0%`) | `133` (`26.6%`) | `117` (`23.4%`) | `59` (`11.8%`) | `58` (`11.6%`) | `27` (`5.4%`) | `42` (`8.4%`) | `1` (`0.2%`) | `3` (`0.6%`) |
| `CAST(...)` expressions | `145` (`29.0%`) | `118` (`23.6%`) | `80` (`16.0%`) | `78` (`15.6%`) | `47` (`9.4%`) | `11` (`2.2%`) | `27` (`5.4%`) | `18` (`3.6%`) | `81` (`16.2%`) | `23` (`4.6%`) | `56` (`11.2%`) | `11` (`2.2%`) | `11` (`2.2%`) |
| `CASE` / `IIF` conditionals | `116` (`23.2%`) | `90` (`18.0%`) | `95` (`19.0%`) | `65` (`13.0%`) | `91` (`18.2%`) | `78` (`15.6%`) | `81` (`16.2%`) | `88` (`17.6%`) | `83` (`16.6%`) | `79` (`15.8%`) | `52` (`10.4%`) | `81` (`16.2%`) | `89` (`17.8%`) |
| Mean extracted query length (chars) | `371.6` | `369.8` | `443.8` | `405.8` | `381.8` | `434.1` | `419.9` | `358.1` | `670.8` | `338.6` | `357.1` | `244.1` | `287.7` |

### Key Comparative Takeaways

1. **`Qwen/Qwen4-35B-A3B (thinking off)` leads `SQL-BLEU` (`0.4342`) and `Exact Match Accuracy` (`4.2%`), ahead of `Qwen/Qwen3.8-27B (thinking off)` (`0.4243`) and `thinkingmachines/Inkling-2-Mini (thinking off)` (`0.4221`):** Evaluated with `--no-enable-thinking` (`2` truncations, `497/500` parsed), `Qwen/Qwen4-35B-A3B (thinking off)` ranks #1 in `SQL-BLEU` (`0.4342`), `0.0099` ahead of `Qwen/Qwen3.8-27B (thinking off)` (`0.4243`, `0` truncations, `497/500` parsed) and `0.0121` ahead of `thinkingmachines/Inkling-2-Mini (thinking off)` (`0.4221`, `484/500` parsed, `2` truncations), followed by `Qwen/Qwen2.5-Coder-32B-Instruct` (`0.3776`), `seeklhy/OmniSQL-14B` (`0.3703`), `seeklhy/OmniSQL-32B` (`0.3699`), `Snowflake/Arctic-Text2SQL-R1-7B` (`0.3620`), `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` (`0.2906`), `Qwen/Qwen2.5-Coder-7B-Instruct` (`0.2880`), `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` (`0.2766`), `griffith-bigdata/FINER-SQL-3B-v2` (`0.2646`), and `Qwen/Qwen2.5-Coder-3B-Instruct` (`0.2130`). `Qwen/Qwen4-35B-A3B (thinking off)` leads component F1 across `select` (`0.401`), `select(no AGG)` (`0.403`), `where` (`0.187`), and `where(no OP)` (`0.254`); `Qwen/Qwen3.8-27B (thinking off)` leads `group(no Having)` (`0.621`), `group` (`0.482`), `and/or` (`0.717`), and `keywords` (`0.319`); and `Inkling-2-Mini (thinking off)` leads `order` (`0.213`).
2. **`Qwen3.8-27B (thinking off)`, `Arctic-Text2SQL-R1-7B`, `Qwen4-35B-A3B (thinking off)`, and `OmniSQL-32B` deliver the highest `Valid SQL Rate` (`96.6%`, `96.0%`, `95.4%`, and `95.4%`):** `Qwen/Qwen3.8-27B (thinking off)` leads at `96.6%` (`483/500`, `0` `unknown_table`, `14` `unknown_column`), ahead of domain-specialized `Snowflake/Arctic-Text2SQL-R1-7B` (`96.0%`, `480/500`, `16` `unknown_column`), `Qwen/Qwen4-35B-A3B (thinking off)` (`95.4%`, `477/500`, `14` `unknown_column`, `3` `syntax_error`, `6` `unknown_table`), and `seeklhy/OmniSQL-32B` (`95.4%`, `477/500`, `21` `unknown_column`), followed by `Arctic-ExCoT-32B` (`93.8%`, `469/500`, `100.0%` parsed), `OmniSQL-14B` (`91.8%`), `Inkling-2-Mini (thinking off)` (`91.6%`, `458/500`, `21` `unknown_column`, `16` `syntax_error`, `5` `unknown_table`), and `Qwen2.5-Coder-32B-Instruct` (`90.4%`, `38` `unknown_column`).
3. **`NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` outperforms `Qwen2.5-Coder-7B-Instruct` on `SQL-BLEU`, `Valid SQL Rate`, and `Exact Match Accuracy`:** Evaluated with `--no-enable-thinking` (`enable_thinking=False` in the chat template) so completions fit within the standard `2048`-token cap (`20` truncations, `447/500` parsed), the 4B looped model reaches `0.2906` `SQL-BLEU`, `74.4%` `Valid SQL Rate` (`372/500`, `63` `unknown_column` errors vs. `107` for `Qwen2.5-Coder-7B`), and `1.4%` `Exact Match Accuracy` (`7/500` vs. `6/500`), while emitting longer queries (`1.249` length ratio, `670.8` mean chars) and `47` `syntax_error` failures.
4. **`Exact Match Accuracy` remains low (`1.2%`–`4.2%`) across all 12 models:** `Qwen/Qwen4-35B-A3B (thinking off)` ranks #1 at `4.2%` (`21/500`, `3` canonical matches with `BLEU = 1.0`), followed by `thinkingmachines/Inkling-2-Mini (thinking off)` at `3.8%` (`19/500`, `4` canonical matches with `BLEU = 1.0`), `Qwen/Qwen3.8-27B (thinking off)` and `Qwen2.5-Coder-32B-Instruct` at `3.0%` (`15/500` each), `OmniSQL-32B` at `2.6%` (`13/500`), `OmniSQL-14B`, `Arctic-Text2SQL-R1-7B`, and `Arctic-ExCoT-32B` at `2.4%` (`12/500` each), `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` at `1.4%` (`7/500`), and `1.2%` (`6/500`) across `Qwen2.5-Coder-7B`, `FINER-SQL-3B`, and `Qwen2.5-Coder-3B`. `reference_parse_success_rate = 1.0` holds across all `500` gold queries.
5. **Length alignment and structural habits drive `SQL-BLEU`:** High unigram/bigram token precision alone does not guarantee high `SQL-BLEU` if generated query length deviates sharply from gold. Models that preserve natural clause lengths and limit brevity penalties (`Qwen4-35B-A3B (thinking off)` length ratio `0.921` / `BP = 0.917`, mean `369.8` chars vs. `371.6` gold; `Qwen3.8-27B (thinking off)` `1.022` / `BP = 1.000`; `Inkling-2-Mini (thinking off)` `0.974` / `BP = 0.973`; `OmniSQL-14B` `0.900`; `OmniSQL-32B` `0.886`; `Qwen2.5-Coder-32B` `0.855`) outscore models that under-generate.
6. **Truncated completions and wildcards:** `Qwen3.8-27B (thinking off)`, `OmniSQL-14B`, `OmniSQL-32B`, and `Arctic-ExCoT-32B` complete all `500` rows with `0` truncations (`0.2%`, `0.0%`, `0.0%`, and `0.8%` wildcards, respectively). `Qwen4-35B-A3B (thinking off)` truncated on `2` queries (`0.2%` wildcards), matching `Inkling-2-Mini (thinking off)` (`2` truncations, `0.8%` wildcards), ahead of `Qwen2.5-Coder-32B` (`4`), `Arctic-Text2SQL-R1-7B` (`9`), and `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` (`20`, `0.9%` wildcards).
7. **Metric complementarity:** `Valid SQL Rate`, `SQL-BLEU`, `ComponentMatching`, and `ExactMatching` capture orthogonal signals—dialect/schema validity vs. AST token overlap vs. per-clause F1 vs. whole-query structural equivalence—and complement execution accuracy (`EX`).

## Comparison with Official BIRD Benchmark Evaluation

How do the metrics computed by `group_by_vibes` compare with the official evaluation methodology published by **[BIRD-bench](https://bird-bench.github.io/)** (Li et al., *Can LLM Already Serve as A Database Interface? A Big Bench for Large-Scale Database Grounded Text-to-SQL*, NeurIPS 2023)?

### 1. Methodology & Metric Alignment

| Evaluation Dimension | Official BIRD Benchmark (`bird-bench.github.io`) | `group_by_vibes` Evaluation Suite |
| :--- | :--- | :--- |
| **Primary Evaluation Metric** | **Execution Accuracy (EX)**: Measures whether executing candidate SQL against the active SQLite database instance returns the identical data table as the gold query. | **Structural & AST Equivalence**: Evaluates `SQL-BLEU`, AST `ExactMatching` (canonical AST equivalence), and per-clause `ComponentMatching` F1 (`select`, `where`, `group`, `order`, `cte`). |
| **Execution Dependency** | **Heavy runtime requirement**: Requires live database engines, gigabytes of underlying database tables loaded on disk, and execution timeouts for runaway/expensive queries. | **Zero execution dependencies**: Operates offline on raw SQL text and parsed ASTs via `sqlglot` without running queries or touching production databases. |
| **Efficiency Metric** | **Valid Efficiency Score (VES)**: Ratios query execution time against gold query time, penalizing slow or unindexed query plans. | **AST Length & Brevity Alignment**: Measures token length ratios, brevity penalties, and clause complexity (e.g., CTE usage, subqueries, and explicit joins). |
| **Grammar & Schema Validation** | Ad-hoc syntax check (whether `sqlite3.connect().cursor().execute()` succeeds or raises an operational exception). | **Dialect-Aware Validation (`ValidSqlRate`)**: Decomposes dialect-specific syntax errors vs. schema grounding hallucinations (`unknown_table` vs. `unknown_column`). |
| **Equivalence Handling** | Handled implicitly via result table matching (set/bag equivalence). | Handled explicitly via AST canonicalization: expression normalization, commutative reordering, and foreign-key join collapse. |

### 2. Why `group_by_vibes` Complements Official BIRD EX

Official BIRD leaderboards rely predominantly on **Execution Accuracy (EX)**. While EX is essential for final task-level validation, relying solely on ad-hoc execution evaluation introduces three key limitations that `group_by_vibes` addresses:

1. **Orthogonal Diagnostic Visibility:**
   * An EX score of `0` does not explain *why* a query failed: did the model hallucinate a column name, emit invalid SQLite syntax, select an unintended projection, or filter with a mismatched constant?
   * `group_by_vibes` separates failure modes: `ValidSqlRate` flags whether the query is syntactically sound and schema-grounded, while `ComponentMatching` isolates clause-by-clause errors (e.g., high `select` F1 alongside degraded `where` F1).

2. **Safe & Fast Offline CI/CD Benchmarking:**
   * Official EX evaluation requires mounting multiple SQLite databases (up to tens of gigabytes in the full BIRD benchmark) and executing untrusted model-generated queries that can lock threads, exhaust memory, or trigger infinite loops.
   * `group_by_vibes` evaluates 500 predictions in under 10 seconds locally on a laptop with zero ML dependencies and zero database infrastructure, enabling continuous integration testing for Text-to-SQL models.

3. **Detection of False Positives from Data Coincidences:**
   * In execution-only evaluation, a query with divergent logic (e.g., selecting the wrong column or omitting a join condition) can accidentally return the same result table on small, empty, or unconstrained database subsets (spurious execution matches).
   * Combining AST structural metrics (`SQL-BLEU` and `ExactMatching`) with EX provides high-confidence verification that the generated query matches the target intent in both form and function.

## Spider 2.0-Lite Comparative Evaluation Report (BigQuery / Snowflake / SQLite, n=250)

Evaluation on `Spider 2.0-Lite` (`multi`, `n = 250`): `Qwen/Qwen4-35B-A3B (thinking off)` vs. `Qwen/Qwen2.5-Coder-32B-Instruct` vs. `seeklhy/OmniSQL-32B` vs. `Qwen/Qwen3.8-27B (thinking off)` vs. `seeklhy/OmniSQL-14B` vs. `thinkingmachines/Inkling-2-Mini (thinking off)` vs. `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` vs. `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2`.

### Run Metadata

* **Dataset & Split:** `xlang-ai/Spider2` (`spider2-lite`, `250` rows: `142` BigQuery, `84` Snowflake, `24` SQLite across `105` databases)
* **Models Compared:** `Qwen/Qwen4-35B-A3B (thinking off)` vs. `Qwen/Qwen2.5-Coder-32B-Instruct` vs. `seeklhy/OmniSQL-32B` vs. `Qwen/Qwen3.8-27B (thinking off)` vs. `seeklhy/OmniSQL-14B` vs. `thinkingmachines/Inkling-2-Mini (thinking off)` vs. `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` vs. `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` vs. `Snowflake/Arctic-Text2SQL-R1-7B` vs. `Qwen/Qwen2.5-Coder-7B-Instruct` vs. `Qwen/Qwen2.5-Coder-3B-Instruct` vs. `griffith-bigdata/FINER-SQL-3B-v2`
* **Extractor & Versions:** `extract_fenced_or_last_sql`, `group_by_vibes` `0.2.5`, `sqlglot` `30.33.0`
* **Score Reports:** `benchmark/logs/spider2_lite_qwen4_35b_a3b_no_think_scores.json`, `benchmark/logs/spider2_lite_qwen_coder_32b_scores.json`, `benchmark/logs/spider2_lite_omnisql_32b_scores.json`, `benchmark/logs/spider2_lite_qwen3_8_27b_no_think_scores.json`, `benchmark/logs/spider2_lite_omnisql_14b_scores.json`, `benchmark/logs/spider2_lite_inkling_2_mini_no_think_scores.json`, `benchmark/logs/spider2_lite_dory_4b_no_think_scores.json`, `benchmark/logs/spider2_lite_arctic_excot_32b_scores.json`, `benchmark/logs/spider2_lite_arctic_text2sql_r1_7b_scores.json`, `benchmark/logs/spider2_lite_qwen_7b_scores.json`, `benchmark/logs/spider2_lite_qwen_3b_scores.json`, `benchmark/logs/spider2_lite_finer_sql_3b_scores.json`

### Headline Comparison

| Metric | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-32B` | `Qwen/Qwen3.8-27B (thinking off)` | `seeklhy/OmniSQL-14B` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.1504` | `0.1401` | `0.1304` | `0.1303` | `0.1237` | `0.1213` | `0.1203` | `0.0940` | `0.0908` | `0.0820` | `0.0658` | `0.0606` |
| **Parsed Queries (SQL-BLEU)** | `239/250` (`95.6%`) | `246/250` (`98.4%`) | `243/250` (`97.2%`) | `231/250` (`92.4%`) | `237/250` (`94.8%`) | `247/250` (`98.8%`) | `215/250` (`86.0%`) | `238/250` (`95.2%`) | `241/250` (`96.4%`) | `238/250` (`95.2%`) | `234/250` (`93.6%`) | `223/250` (`89.2%`) |
| **Exact Match Accuracy** | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) |
| **Valid SQL Rate** | `47.6%` (`119/250`) | `44.4%` (`111/250`) | `48.0%` (`120/250`) | `56.0%` (`140/250`) | `42.8%` (`107/250`) | `48.4%` (`121/250`) | `35.6%` (`89/250`) | `38.4%` (`96/250`) | `50.0%` (`125/250`) | `38.0%` (`95/250`) | `27.6%` (`69/250`) | `42.0%` (`105/250`) |
| **Wildcard Rate (`SELECT *`)** | `5.0%` (`12/239`) | `1.2%` (`3/246`) | `0.8%` (`2/243`) | `3.5%` (`8/231`) | `0.8%` (`2/237`) | `2.8%` (`7/247`) | `7.9%` (`17/215`) | `2.9%` (`7/238`) | `2.1%` (`5/241`) | `1.3%` (`3/238`) | `0.4%` (`1/234`) | `0.9%` (`2/223`) |
| **Truncated Completions** | `6` | `1` | `7` | `43` | `9` | `1` | `20` | `1` | `17` | `3` | `12` | `18` |

### Breakdown by Dialect

| Dialect | Rows | Qwen4-35B-A3B (thinking off) SQL-BLEU | Qwen2.5-Coder-32B-Instruct SQL-BLEU | OmniSQL-32B SQL-BLEU | Qwen3.8-27B (thinking off) SQL-BLEU | OmniSQL-14B SQL-BLEU | Inkling-2-Mini (thinking off) SQL-BLEU | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) SQL-BLEU | Qwen-2.5-coder-Arctic-ExCoT-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen4-35B-A3B (thinking off) Valid SQL | Qwen2.5-Coder-32B-Instruct Valid SQL | OmniSQL-32B Valid SQL | Qwen3.8-27B (thinking off) Valid SQL | OmniSQL-14B Valid SQL | Inkling-2-Mini (thinking off) Valid SQL | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Valid SQL | Qwen-2.5-coder-Arctic-ExCoT-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen4-35B-A3B (thinking off) Exact Match | Qwen2.5-Coder-32B-Instruct Exact Match | OmniSQL-32B Exact Match | Qwen3.8-27B (thinking off) Exact Match | OmniSQL-14B Exact Match | Inkling-2-Mini (thinking off) Exact Match | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Exact Match | Qwen-2.5-coder-Arctic-ExCoT-32B Exact Match | Arctic-Text2SQL-R1-7B Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match | FINER-SQL-3B-v2 Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bigquery` | 142 | `0.1733` | `0.1709` | `0.1626` | `0.1429` | `0.1551` | `0.1394` | `0.1243` | `0.1223` | `0.1083` | `0.1028` | `0.0800` | `0.0754` | `56.3%` (`80`) | `57.7%` (`82`) | `64.8%` (`92`) | `61.3%` (`87`) | `55.6%` (`79`) | `64.8%` (`92`) | `47.2%` (`67`) | `47.9%` (`68`) | `65.5%` (`93`) | `54.2%` (`77`) | `38.0%` (`54`) | `57.0%` (`81`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |
| `snowflake` | 84 | `0.1132` | `0.0871` | `0.0706` | `0.1044` | `0.0704` | `0.0866` | `0.1013` | `0.0491` | `0.0538` | `0.0459` | `0.0491` | `0.0338` | `23.8%` (`20`) | `17.9%` (`15`) | `14.3%` (`12`) | `44.0%` (`37`) | `14.3%` (`12`) | `14.3%` (`12`) | `10.7%` (`9`) | `13.1%` (`11`) | `15.5%` (`13`) | `7.1%` (`6`) | `4.8%` (`4`) | `11.9%` (`10`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |
| `sqlite` | 24 | `0.1430` | `0.1446` | `0.1464` | `0.1486` | `0.1311` | `0.1335` | `0.1556` | `0.0853` | `0.1143` | `0.0813` | `0.0362` | `0.0596` | `79.2%` (`19`) | `58.3%` (`14`) | `66.7%` (`16`) | `66.7%` (`16`) | `66.7%` (`16`) | `70.8%` (`17`) | `54.2%` (`13`) | `70.8%` (`17`) | `79.2%` (`19`) | `50.0%` (`12`) | `45.8%` (`11`) | `58.3%` (`14`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |

### Failure Breakdown (`valid_sql_rate.failure_counts`)

| Failure Reason | `Qwen/Qwen4-35B-A3B (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-32B` | `Qwen/Qwen3.8-27B (thinking off)` | `seeklhy/OmniSQL-14B` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unknown_column` | `51` | `75` | `70` | `47` | `72` | `66` | `78` | `87` | `74` | `93` | `115` | `72` |
| `syntax_error` | `11` | `4` | `7` | `18` | `13` | `3` | `34` | `2` | `8` | `12` | `15` | `18` |
| `unknown_table` | `69` | `60` | `53` | `44` | `58` | `60` | `48` | `55` | `42` | `50` | `50` | `46` |
| `multi_statement` | `0` | `0` | `0` | `0` | `0` | `0` | `1` | `0` | `1` | `0` | `1` | `6` |
| `extraction_failed` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `10` | `0` | `0` | `0` | `2` |
| `extraction_error` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| `empty_input` | `0` | `0` | `0` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `1` |
| `command_fallback` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |

### Key Comparative Takeaways

1. **Top `SQL-BLEU` vs. top `Valid SQL Rate` split across models:** `Qwen/Qwen4-35B-A3B (thinking off)` leads overall `SQL-BLEU` (`0.1504`, `239/250` parsed, `6` truncations), ahead of `Qwen/Qwen2.5-Coder-32B-Instruct` (`0.1401`, `246/250` parsed, `1` truncation), `seeklhy/OmniSQL-32B` (`0.1304`), and `Qwen/Qwen3.8-27B (thinking off)` (`0.1303`), while `Qwen/Qwen3.8-27B (thinking off)` leads overall `Valid SQL Rate` (`56.0%`, `140/250`), ahead of `Snowflake/Arctic-Text2SQL-R1-7B` (`50.0%`, `125/250`), `thinkingmachines/Inkling-2-Mini (thinking off)` (`48.4%`, `121/250`, highest parsed rate at `247/250`, `98.8%`), `seeklhy/OmniSQL-32B` (`48.0%`, `120/250`), and `Qwen/Qwen4-35B-A3B (thinking off)` (`47.6%`, `119/250`).
2. **Snowflake drives the sharpest dialect gap:** Across all 12 models, `snowflake` (`84` rows) records lower `Valid SQL Rate` (`4.8%`–`44.0%`) and `SQL-BLEU` (`0.0338`–`0.1132`) than `bigquery` (`142` rows, `38.0%`–`65.5%` valid SQL, `0.0754`–`0.1733` `SQL-BLEU`) and `sqlite` (`24` rows, `45.8%`–`79.2%` valid SQL, `0.0362`–`0.1556` `SQL-BLEU`). `Qwen/Qwen4-35B-A3B (thinking off)` leads `SQL-BLEU` on both `bigquery` (`0.1733`) and `snowflake` (`0.1132`) and ties #1 on `sqlite` `Valid SQL Rate` (`79.2%`, `19/24`), while `Qwen/Qwen3.8-27B (thinking off)` leads `snowflake` `Valid SQL Rate` (`44.0%`, `37/84`, ahead of `Qwen/Qwen4-35B-A3B (thinking off)` at `23.8%`, `20/84`).
3. **Schema grounding (`unknown_column` and `unknown_table`) dominates failures:** All 12 models achieve `86.0%`–`98.8%` parsed queries (`Inkling-2-Mini (thinking off)` leads at `98.8%` with `3` `syntax_error` failures and `1` truncation), yet `unknown_column` (`47`–`115` per model) and `unknown_table` (`42`–`69` per model, highest on `Qwen/Qwen4-35B-A3B (thinking off)` at `69` alongside `51` `unknown_column`) account for the majority of `Valid SQL Rate` failures under multi-table enterprise schemas (`105` databases), whereas `syntax_error` stays lower (`2`–`34`).
4. **Small-model trade-offs (`Inkling-2-Mini` / `4B` vs. `7B` vs. `3B`):** `thinkingmachines/Inkling-2-Mini (thinking off)` ranks #6 overall on `SQL-BLEU` (`0.1213`) and #3 on `Valid SQL Rate` (`48.4%`, tied for #2 on `bigquery` at `64.8%`), just ahead of `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` (`0.1203`, leading `sqlite` `SQL-BLEU` at `0.1556`, though with `86.0%` parsed, `34` `syntax_error`, and `7.9%` wildcards). Both outscore `Arctic-ExCoT-32B` (`0.0940`, #8), `Arctic-Text2SQL-R1-7B` (`0.0908`, #9 overall, #2 `Valid SQL Rate` at `50.0%`), and `Qwen2.5-Coder-7B-Instruct` (`0.0820`, #10).
5. **Zero whole-query `Exact Match Accuracy` (`0.0%` across all 12 models) and higher truncation:** Unlike BIRD Mini-Dev (`1.2%`–`4.2%` exact match), no model achieves an exact structural AST match on Spider 2.0-Lite's long analytical queries. Truncations are also more frequent (`1`–`43` per model, highest on `Qwen/Qwen3.8-27B (thinking off)` at `43` and `Dory1.0-4B-BF16 (thinking off)` at `20`, while `Qwen4-35B-A3B (thinking off)` hit `6` and `Inkling-2-Mini (thinking off)` and `Arctic-ExCoT-32B` hit `1`).

## Comparison with Official Spider 2.0-Lite Benchmark Evaluation

How do the metrics computed by `group_by_vibes` compare with the official evaluation methodology published by **[Spider 2.0-Lite](https://spider2-sql.github.io/)** (Lei et al., *Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows*, ICLR 2025) in `xlang-ai/Spider2`?

### 1. Methodology & Metric Alignment

| Evaluation Dimension | Official Spider 2.0-Lite (`spider2-sql.github.io`) | `group_by_vibes` Evaluation Suite |
| :--- | :--- | :--- |
| **Primary Evaluation Metric** | **Execution Accuracy (EX)**: Executes predicted SQL on target warehouses/engines and compares result tables against gold execution outputs. | **Multi-Dialect AST & Structural Evaluation**: Evaluates `SQL-BLEU`, AST `ExactMatching`, `ComponentMatching`, `ValidSqlRate`, and `WildcardDetector` per dialect slice and weighted overall. |
| **Execution & Cloud Dependency** | **Cloud & local DB runtime required**: Requires active **BigQuery** and **Snowflake** accounts/credentials, warehouse compute quotas, and local SQLite files. | **Zero cloud credentials or execution**: Runs offline from extracted `DDL.csv` + metadata JSON schemas via `sqlglot` without network calls or query billing. |
| **Dialect Coverage** | Routes queries across **BigQuery**, **Snowflake**, and **SQLite** drivers during evaluation. | Dispatches each row dynamically by target dialect (`"bigquery"`, `"snowflake"`, `"sqlite"`) for AST parsing, canonicalization, and identifier qualification. |
| **Grammar & Schema Validation** | Surface-level runtime exceptions returned by BigQuery/Snowflake/SQLite clients on invalid SQL. | **Structured Failure Taxonomy (`ValidSqlRate`)**: Separates dialect syntax errors (`syntax_error`) from table/column hallucinations (`unknown_table`, `unknown_column`) per dialect. |
| **Task Split Scope** | Full `547`-task split with private gold outputs hosted via official submission/eval scripts. | Evaluates all `250` public-gold SQL tasks (`142` BigQuery, `84` Snowflake, `24` SQLite) across reference-based and reference-free metrics, or all `547` tasks reference-free with `--no-gold-only`. |

### 2. Why `group_by_vibes` Complements Official Spider 2.0-Lite EX

1. **Zero Cloud Warehouse Setup for Rapid Iteration & CI:**
   * Running official Spider 2.0-Lite execution requires provisioning live BigQuery projects and Snowflake warehouses alongside billing controls for expensive analytical scans across terabyte-scale schemas.
   * `benchmark/spider2_lite_eval.py score` evaluates all `250` multi-dialect predictions offline in seconds with zero credentials, zero cloud cost, and zero external dependencies beyond `sqlglot`.
2. **Per-Dialect & Failure-Mode Isolation:**
   * Execution-only pass/fail does not separate dialect grammar errors (e.g., Snowflake vs. BigQuery syntax) from schema linking errors across large multi-table databases (`105` databases).
   * `ValidSqlRate` isolates whether failures come from `unknown_column`, `unknown_table`, or `syntax_error` per dialect, exposing sharp cross-dialect gaps such as Snowflake schema grounding (`4.8%`–`44.0%`).
3. **Reference-Free Screening on Non-Public Tasks (`--no-gold-only`):**
   * Beyond the `250` public-gold tasks, Spider 2.0-Lite includes `297` tasks whose reference SQL/outputs are held back (`547` total).
   * Passing `--no-gold-only` runs `ValidSqlRate` and `WildcardDetector` across all `547` tasks to audit syntax conformance, schema grounding, and wildcard emission without requiring gold SQL.
4. **Single-Shot Evaluation vs. Official Agentic Execution Loops:**
   * Official Spider 2.0-Lite leaderboard entries typically wrap models in multi-step agent harnesses with schema linking, live warehouse execution, and iterative error correction, whereas `benchmark/spider2_lite_eval.py` evaluates standalone models in single-shot mode under a uniform `12,000`-character schema prompt budget and `2048`-token output cap.
   * This isolation explains two divergences in single-shot results: `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` (trained for execution-guided chain-of-thought) ranks #8 in `SQL-BLEU` (`0.0940`, `38.4%` `Valid SQL Rate`) without multi-turn execution feedback—trailing `Qwen/Qwen4-35B-A3B (thinking off)` (`0.1504`), `Qwen/Qwen2.5-Coder-32B-Instruct` (`0.1401`), and `seeklhy/OmniSQL-32B` (`0.1304`)—while `Qwen/Qwen3.8-27B (thinking off)` hits `43` truncations at the `2048`-token cap (pulling `SQL-BLEU` to #4 at `0.1303`) while still leading overall `Valid SQL Rate` (`56.0%`) and Snowflake `Valid SQL Rate` (`44.0%` vs. `23.8%` for the next-highest model `Qwen/Qwen4-35B-A3B (thinking off)`).


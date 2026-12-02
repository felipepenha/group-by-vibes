# Reference Benchmarks (`birdsql/bird_mini_dev`)

All five evaluators are exercised together in the isolated benchmark harness under [`benchmark/`](https://github.com/felipepenha/group-by-vibes/blob/main/benchmark/README.md) against **[`birdsql/bird_mini_dev`](https://huggingface.co/datasets/birdsql/bird_mini_dev)** (`sqlite`, full `500` rows: `460` challenging, `32` moderate, `8` simple across `11` databases).

> **Note:** ML inference dependencies (`transformers`, `torch`, `datasets`, `huggingface_hub`, `accelerate`) live strictly under `[project.optional-dependencies] examples` so the core package stays `sqlglot`-only. Offline `score` runs execute with zero ML dependencies.

---

## Offline Re-Scoring Command

```bash
# Score the bundled 5-row smoke fixture with core dependencies only
uv run python benchmark/bird_eval.py score \
  --input benchmark/fixtures/bird_sample.jsonl
```

See [`benchmark/README.md`](https://github.com/felipepenha/group-by-vibes/blob/main/benchmark/README.md), [`benchmark/bird_eval.py`](https://github.com/felipepenha/group-by-vibes/blob/main/benchmark/bird_eval.py), and [`benchmark/spider2_lite_eval.py`](https://github.com/felipepenha/group-by-vibes/blob/main/benchmark/spider2_lite_eval.py) for BIRD Mini-Dev and Spider 2.0-Lite `generate` / `score` CLI flags and DDL `{table: [columns]}` + `foreign_keys` extraction details.

---

## Comparative Summary (SQLite, `n = 500`)

Evaluated with `extract_fenced_or_last_sql`, `group_by_vibes` `0.2.1`, and `sqlglot` `30.33.0`:

| Metric | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.4243` | `0.4221` | `0.3776` | `0.3703` | `0.3699` | `0.3620` | `0.2906` | `0.2880` | `0.2766` | `0.2646` | `0.2130` |
| **Parsed Queries (SQL-BLEU)** | `497/500` (`99.4%`) | `484/500` (`96.8%`) | `493/500` (`98.6%`) | `495/500` (`99.0%`) | `498/500` (`99.6%`) | `496/500` (`99.2%`) | `447/500` (`89.4%`) | `483/500` (`96.6%`) | `500/500` (`100.0%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) |
| **Exact Match Accuracy** | `3.0%` (`15/500`) | `3.8%` (`19/500`) | `3.0%` (`15/500`) | `2.4%` (`12/500`) | `2.6%` (`13/500`) | `2.4%` (`12/500`) | `1.4%` (`7/500`) | `1.2%` (`6/500`) | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) |
| **Valid SQL Rate** | `96.6%` (`483/500`) | `91.6%` (`458/500`) | `90.4%` (`452/500`) | `91.8%` (`459/500`) | `95.4%` (`477/500`) | `96.0%` (`480/500`) | `74.4%` (`372/500`) | `72.0%` (`360/500`) | `93.8%` (`469/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.2%` (`1/497`) | `0.8%` (`4/484`) | `0.2%` (`1/493`) | `0.0%` (`0/495`) | `0.0%` (`0/498`) | `0.0%` (`0/496`) | `0.9%` (`4/447`) | `0.4%` (`2/483`) | `0.8%` (`4/500`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) |

### Component Matching F1 (`bird_mini_dev`, `n = 500`)

Every single one of the **`500/500` (`100.0%`)** gold SQLite queries in `bird_mini_dev` parses and decomposes cleanly through `matching.py`—whereas `taoyds/spider/process_sql.py` fails on `>90%` and flat-dict lowering fails on `75.2%` (`376/500`).

| Component | `Qwen/Qwen3.8-27B (thinking off)` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.385` | `0.374` | `0.356` | `0.326` | `0.327` | `0.343` | `0.247` | `0.275` | `0.344` | `0.279` | `0.219` |
| `select(no AGG)` | `0.387` | `0.374` | `0.356` | `0.328` | `0.327` | `0.345` | `0.249` | `0.279` | `0.348` | `0.281` | `0.219` |
| `where` | `0.159` | `0.154` | `0.149` | `0.134` | `0.140` | `0.153` | `0.073` | `0.111` | `0.129` | `0.126` | `0.102` |
| `where(no OP)` | `0.235` | `0.209` | `0.197` | `0.194` | `0.187` | `0.202` | `0.114` | `0.146` | `0.159` | `0.155` | `0.129` |
| `group(no Having)` | `0.621` | `0.536` | `0.495` | `0.481` | `0.486` | `0.486` | `0.269` | `0.444` | `0.420` | `0.420` | `0.352` |
| `group` | `0.482` | `0.402` | `0.392` | `0.342` | `0.350` | `0.355` | `0.107` | `0.311` | `0.283` | `0.303` | `0.215` |
| `order` | `0.189` | `0.213` | `0.195` | `0.149` | `0.147` | `0.148` | `0.090` | `0.105` | `0.132` | `0.097` | `0.085` |
| `and/or` | `0.717` | `0.677` | `0.672` | `0.650` | `0.676` | `0.680` | `0.642` | `0.614` | `0.659` | `0.640` | `0.655` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.319` | `0.291` | `0.312` | `0.292` | `0.313` | `0.299` | `0.235` | `0.270` | `0.268` | `0.241` | `0.271` |
| `cte` | `0.000` | `0.007` | `0.000` | `0.007` | `0.014` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

!!! info "Bug Fix Visible in Real Numbers"
    In upstream `taoyds/spider/evaluation.py:604-605`, `IUEN` across all eleven models (and `cte` across eight of the eleven models, with `0.2%`–`17.6%` CTE rate vs. `30.0%` in gold) would have reported **`1.000`** because `precision = 0.0` and `recall = 0.0` despite emitted `CTE` or `IUEN` clauses. Fixing the zero-match F1 condition reports the true **`0.000`** score while `OmniSQL-32B` (`23.4%` CTE rate) records `0.014`, `Inkling-2-Mini (thinking off)` (`28.4%` CTE rate) records `0.007`, and `OmniSQL-14B` (`26.6%` CTE rate) records `0.007`.

---

## Spider 2.0-Lite Summary (BigQuery / Snowflake / SQLite)

Evaluated with `extract_fenced_or_last_sql`, `group_by_vibes` `0.2.1`, and `sqlglot` `30.33.0`:

| Metric | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-32B` | `Qwen/Qwen3.8-27B (thinking off)` | `seeklhy/OmniSQL-14B` | `thinkingmachines/Inkling-2-Mini (thinking off)` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Qwen/Qwen2.5-Coder-3B-Instruct` | `griffith-bigdata/FINER-SQL-3B-v2` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.1401` | `0.1304` | `0.1303` | `0.1237` | `0.1213` | `0.1203` | `0.0940` | `0.0908` | `0.0820` | `0.0658` | `0.0606` |
| **Parsed Queries (SQL-BLEU)** | `246/250` (`98.4%`) | `243/250` (`97.2%`) | `231/250` (`92.4%`) | `237/250` (`94.8%`) | `247/250` (`98.8%`) | `215/250` (`86.0%`) | `238/250` (`95.2%`) | `241/250` (`96.4%`) | `238/250` (`95.2%`) | `234/250` (`93.6%`) | `223/250` (`89.2%`) |
| **Exact Match Accuracy** | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) | `0.0%` (`0/250`) |
| **Valid SQL Rate** | `44.4%` (`111/250`) | `48.0%` (`120/250`) | `56.0%` (`140/250`) | `42.8%` (`107/250`) | `48.4%` (`121/250`) | `35.6%` (`89/250`) | `38.4%` (`96/250`) | `50.0%` (`125/250`) | `38.0%` (`95/250`) | `27.6%` (`69/250`) | `42.0%` (`105/250`) |
| **Wildcard Rate (`SELECT *`)** | `1.2%` (`3/246`) | `0.8%` (`2/243`) | `3.5%` (`8/231`) | `0.8%` (`2/237`) | `2.8%` (`7/247`) | `7.9%` (`17/215`) | `2.9%` (`7/238`) | `2.1%` (`5/241`) | `1.3%` (`3/238`) | `0.4%` (`1/234`) | `0.9%` (`2/223`) |
| **Truncated Completions** | `1` | `7` | `43` | `9` | `1` | `20` | `1` | `17` | `3` | `12` | `18` |

### Breakdown by Dialect (`spider2-lite`)

| Dialect | Rows | Qwen2.5-Coder-32B-Instruct SQL-BLEU | OmniSQL-32B SQL-BLEU | Qwen3.8-27B (thinking off) SQL-BLEU | OmniSQL-14B SQL-BLEU | Inkling-2-Mini (thinking off) SQL-BLEU | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) SQL-BLEU | Qwen-2.5-coder-Arctic-ExCoT-32B SQL-BLEU | Arctic-Text2SQL-R1-7B SQL-BLEU | Qwen2.5-Coder-7B-Instruct SQL-BLEU | Qwen2.5-Coder-3B-Instruct SQL-BLEU | FINER-SQL-3B-v2 SQL-BLEU | Qwen2.5-Coder-32B-Instruct Valid SQL | OmniSQL-32B Valid SQL | Qwen3.8-27B (thinking off) Valid SQL | OmniSQL-14B Valid SQL | Inkling-2-Mini (thinking off) Valid SQL | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Valid SQL | Qwen-2.5-coder-Arctic-ExCoT-32B Valid SQL | Arctic-Text2SQL-R1-7B Valid SQL | Qwen2.5-Coder-7B-Instruct Valid SQL | Qwen2.5-Coder-3B-Instruct Valid SQL | FINER-SQL-3B-v2 Valid SQL | Qwen2.5-Coder-32B-Instruct Exact Match | OmniSQL-32B Exact Match | Qwen3.8-27B (thinking off) Exact Match | OmniSQL-14B Exact Match | Inkling-2-Mini (thinking off) Exact Match | NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off) Exact Match | Qwen-2.5-coder-Arctic-ExCoT-32B Exact Match | Arctic-Text2SQL-R1-7B Exact Match | Qwen2.5-Coder-7B-Instruct Exact Match | Qwen2.5-Coder-3B-Instruct Exact Match | FINER-SQL-3B-v2 Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bigquery` | 142 | `0.1709` | `0.1626` | `0.1429` | `0.1551` | `0.1394` | `0.1243` | `0.1223` | `0.1083` | `0.1028` | `0.0800` | `0.0754` | `57.7%` (`82`) | `64.8%` (`92`) | `61.3%` (`87`) | `55.6%` (`79`) | `64.8%` (`92`) | `47.2%` (`67`) | `47.9%` (`68`) | `65.5%` (`93`) | `54.2%` (`77`) | `38.0%` (`54`) | `57.0%` (`81`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |
| `snowflake` | 84 | `0.0871` | `0.0706` | `0.1044` | `0.0704` | `0.0866` | `0.1013` | `0.0491` | `0.0538` | `0.0459` | `0.0491` | `0.0338` | `17.9%` (`15`) | `14.3%` (`12`) | `44.0%` (`37`) | `14.3%` (`12`) | `14.3%` (`12`) | `10.7%` (`9`) | `13.1%` (`11`) | `15.5%` (`13`) | `7.1%` (`6`) | `4.8%` (`4`) | `11.9%` (`10`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |
| `sqlite` | 24 | `0.1446` | `0.1464` | `0.1486` | `0.1311` | `0.1335` | `0.1556` | `0.0853` | `0.1143` | `0.0813` | `0.0362` | `0.0596` | `58.3%` (`14`) | `66.7%` (`16`) | `66.7%` (`16`) | `66.7%` (`16`) | `70.8%` (`17`) | `54.2%` (`13`) | `70.8%` (`17`) | `79.2%` (`19`) | `50.0%` (`12`) | `45.8%` (`11`) | `58.3%` (`14`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) | `0.0%` (`0`) |

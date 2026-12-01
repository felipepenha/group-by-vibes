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

Evaluated with `extract_fenced_or_last_sql`, `group_by_vibes` `0.2.0`, and `sqlglot` `30.33.0`:

| Metric | `Qwen/Qwen3.8-27B (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SQL-BLEU** | `0.4243` | `0.3776` | `0.3703` | `0.3699` | `0.3620` | `0.2906` | `0.2880` | `0.2766` | `0.2646` | `0.2130` |
| **Parsed Queries (SQL-BLEU)** | `497/500` (`99.4%`) | `493/500` (`98.6%`) | `495/500` (`99.0%`) | `498/500` (`99.6%`) | `496/500` (`99.2%`) | `447/500` (`89.4%`) | `483/500` (`96.6%`) | `500/500` (`100.0%`) | `495/500` (`99.0%`) | `478/500` (`95.6%`) |
| **Exact Match Accuracy** | `3.0%` (`15/500`) | `3.0%` (`15/500`) | `2.4%` (`12/500`) | `2.6%` (`13/500`) | `2.4%` (`12/500`) | `1.4%` (`7/500`) | `1.2%` (`6/500`) | `2.4%` (`12/500`) | `1.2%` (`6/500`) | `1.2%` (`6/500`) |
| **Valid SQL Rate** | `96.6%` (`483/500`) | `90.4%` (`452/500`) | `91.8%` (`459/500`) | `95.4%` (`477/500`) | `96.0%` (`480/500`) | `74.4%` (`372/500`) | `72.0%` (`360/500`) | `93.8%` (`469/500`) | `84.2%` (`421/500`) | `56.2%` (`281/500`) |
| **Wildcard Rate (`SELECT *`)** | `0.2%` (`1/497`) | `0.2%` (`1/493`) | `0.0%` (`0/495`) | `0.0%` (`0/498`) | `0.0%` (`0/496`) | `0.9%` (`4/447`) | `0.4%` (`2/483`) | `0.8%` (`4/500`) | `0.0%` (`0/495`) | `0.0%` (`0/478`) |

### Component Matching F1 (`bird_mini_dev`, `n = 500`)

Every single one of the **`500/500` (`100.0%`)** gold SQLite queries in `bird_mini_dev` parses and decomposes cleanly through `matching.py`—whereas `taoyds/spider/process_sql.py` fails on `>90%` and flat-dict lowering fails on `75.2%` (`376/500`).

| Component | `Qwen/Qwen3.8-27B (thinking off)` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `seeklhy/OmniSQL-14B` | `seeklhy/OmniSQL-32B` | `Snowflake/Arctic-Text2SQL-R1-7B` | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (thinking off)` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `Snowflake/Qwen-2.5-coder-Arctic-ExCoT-32B` | `griffith-bigdata/FINER-SQL-3B-v2` | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `select` | `0.385` | `0.356` | `0.326` | `0.327` | `0.343` | `0.247` | `0.275` | `0.344` | `0.279` | `0.219` |
| `select(no AGG)` | `0.387` | `0.356` | `0.328` | `0.327` | `0.345` | `0.249` | `0.279` | `0.348` | `0.281` | `0.219` |
| `where` | `0.159` | `0.149` | `0.134` | `0.140` | `0.153` | `0.073` | `0.111` | `0.129` | `0.126` | `0.102` |
| `where(no OP)` | `0.235` | `0.197` | `0.194` | `0.187` | `0.202` | `0.114` | `0.146` | `0.159` | `0.155` | `0.129` |
| `group(no Having)` | `0.621` | `0.495` | `0.481` | `0.486` | `0.486` | `0.269` | `0.444` | `0.420` | `0.420` | `0.352` |
| `group` | `0.482` | `0.392` | `0.342` | `0.350` | `0.355` | `0.107` | `0.311` | `0.283` | `0.303` | `0.215` |
| `order` | `0.189` | `0.195` | `0.149` | `0.147` | `0.148` | `0.090` | `0.105` | `0.132` | `0.097` | `0.085` |
| `and/or` | `0.717` | `0.672` | `0.650` | `0.676` | `0.680` | `0.642` | `0.614` | `0.659` | `0.640` | `0.655` |
| `IUEN` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `keywords` | `0.319` | `0.312` | `0.292` | `0.313` | `0.299` | `0.235` | `0.270` | `0.268` | `0.241` | `0.271` |
| `cte` | `0.000` | `0.000` | `0.007` | `0.014` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

!!! info "Bug Fix Visible in Real Numbers"
    In upstream `taoyds/spider/evaluation.py:604-605`, `IUEN` across all ten models (and `cte` across eight of the ten models, with `0.2%`–`17.6%` CTE rate vs. `30.0%` in gold) would have reported **`1.000`** because `precision = 0.0` and `recall = 0.0` despite emitted `CTE` or `IUEN` clauses. Fixing the zero-match F1 condition reports the true **`0.000`** score while `OmniSQL-14B` (`26.6%` CTE rate) records `0.007` and `OmniSQL-32B` (`23.4%` CTE rate) records `0.014`.

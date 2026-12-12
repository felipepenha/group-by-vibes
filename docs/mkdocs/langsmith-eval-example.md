# LangSmith Eval Example

**`group-by-vibes`** is intentionally a focused SQL evaluation library—not an agent orchestration framework or experiment tracker. In production Text2SQL workflows, it is meant to sit inside your existing evaluation harness or observability pipeline: your SQL agent runs against a golden dataset (or live traffic), and `group-by-vibes` scores the generated SQL deterministically on `sqlglot` ASTs alongside your traces, latency, and token cost—with **zero live database execution** and **zero LLM-as-a-judge calls**.

!!! note "Framework-Agnostic by Design"
    This guide uses **LangChain + LangGraph + LangSmith** as a concrete, widely adopted quickstart. If you build agents with another workflow or evaluation stack—such as LlamaIndex, CrewAI, PydanticAI, DSPy, Braintrust, Arize Phoenix, W&B Weave, MLflow, or a plain `pytest` CI script—the integration pattern is identical: pass your predicted SQL, reference SQL, and schemas into `group_by_vibes.compute_*` (or `load(...)`).

```mermaid
flowchart TD
    DS["LangSmith Golden Dataset (question, schema, golden sql)"]
    AGENT["LangGraph SQL Agent (LangChain LLM, auto-traced)"]
    BATCH["gbv_batch_eval (group-by-vibes batch compute_*)"]
    UI["LangSmith Experiment & Traces"]

    DS --> AGENT
    AGENT --> BATCH
    BATCH --> UI
```

---

## Setup

Install `group-by-vibes` alongside LangChain, LangGraph, and LangSmith (`group-by-vibes` itself depends only on `sqlglot>=30.0.0,<31.0.0`), then enable LangSmith tracing:

```bash
# With uv
uv add group-by-vibes langchain langchain-openai langgraph langsmith

# Or with pip
pip install group-by-vibes langchain langchain-openai langgraph langsmith

export OPENAI_API_KEY="your-openai-api-key"
export LANGSMITH_TRACING="true"
export LANGSMITH_API_KEY="your-langsmith-api-key"
export LANGSMITH_PROJECT="sql-agent-evals"
```

### Expected Golden Dataset Shape

Each example in your LangSmith-hosted dataset (`"my-sql-golden-set"`) only needs a `question` and `schema` in `inputs` (plus optional `dialect` and `foreign_keys`) and the golden `sql` in `outputs`:

```json
{
  "inputs": {
    "question": "List names of active users with at least one order",
    "dialect": "postgres",
    "schema": {
      "users": ["id", "name", "status"],
      "orders": ["id", "user_id"]
    },
    "foreign_keys": [["users.id", "orders.user_id"]]
  },
  "outputs": {
    "sql": "SELECT DISTINCT u.name FROM users u JOIN orders o ON u.id = o.user_id WHERE u.status = 'active'"
  }
}
```

---

## Step 1: Define the Batch Evaluator (`evaluators.py`)

LangSmith invokes each function in `summary_evaluators=[...]` once per experiment with all `runs` and `examples`. That maps directly onto `group-by-vibes`'s stateless batch `compute_*` helpers—giving you corpus **SQL-BLEU**, **Exact Matching**, **Component Matching**, **Valid SQL Rate**, and **Wildcard Rate** in a single function.

Save this as `evaluators.py` (you can run `python evaluators.py` right away to test it locally with zero API keys):

```python
from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import group_by_vibes as gbv


def gbv_batch_eval(
    runs: Sequence[Any],
    examples: Sequence[Any],
    *,
    dialect: str = "postgres",
) -> list[dict[str, Any]]:
    """Score an entire LangSmith experiment batch with group-by-vibes."""
    if not runs:
        return []

    # For multi-dialect datasets, group runs/examples by normalized dialect before scoring.
    preds = [str((r.outputs or {}).get("sql", "")) for r in runs]
    refs = [str((e.outputs or {})["sql"]) for e in examples]
    schemas = [(e.inputs or {}).get("schema") for e in examples]
    fks = [(e.inputs or {}).get("foreign_keys") for e in examples]

    kw: dict[str, Any] = {
        "dialect": dialect,
        "extractor": gbv.extract_fenced_or_last_sql,
    }
    bleu = gbv.compute_sql_bleu(preds, refs, **kw)
    em = gbv.compute_exact_matching(preds, refs, schemas=schemas, foreign_keys=fks, **kw)
    cm = gbv.compute_component_matching(preds, refs, schemas=schemas, foreign_keys=fks, **kw)
    valid = gbv.compute_valid_sql_rate(preds, schemas, **kw)
    wild = gbv.compute_wildcard_detector(preds, **kw)

    failures = {k: v for k, v in valid["failure_counts"].items() if v > 0}
    results: list[dict[str, Any]] = [
        {"key": "sql_bleu", "score": bleu["bleu"]},
        {"key": "exact_match", "score": em["exact_match"]},
        {
            "key": "valid_sql_rate",
            "score": valid["valid_sql_rate"],
            "comment": f"failures={failures}" if failures else "clean",
        },
        {"key": "wildcard_rate", "score": wild["wildcard_rate"]},
    ]
    for clause in ("select", "where"):
        clause_f1 = cm["components"][clause]["f1"]
        if clause_f1 is not None:
            results.append({"key": f"{clause}_f1", "score": clause_f1})
    return results


# Self-contained local smoke test (no LangSmith credentials needed)
mock_examples = [
    SimpleNamespace(
        inputs={"schema": {"users": ["id", "name", "status"]}},
        outputs={"sql": "SELECT name FROM users WHERE status = 'active'"},
    ),
    SimpleNamespace(
        inputs={"schema": {"users": ["id", "name", "status"]}},
        outputs={"sql": "SELECT COUNT(*) FROM users"},
    ),
]
mock_runs = [
    SimpleNamespace(outputs={"sql": "```sql\nSELECT name FROM users WHERE 'active' = status\n```"}),
    SimpleNamespace(outputs={"sql": "SELECT COUNT(1) FROM users"}),
]
scores = {item["key"]: item["score"] for item in gbv_batch_eval(mock_runs, mock_examples)}
assert scores["sql_bleu"] is not None
assert scores["exact_match"] == 1.0
assert scores["select_f1"] == 1.0
assert scores["where_f1"] == 1.0
assert scores["valid_sql_rate"] == 1.0
assert scores["wildcard_rate"] == 0.0
```

---

## Step 2: Run Traced Batch Evals (`run_eval.py`)

Point `client.evaluate(...)` at your LangSmith-hosted golden dataset (`data="my-sql-golden-set"`). Every call to `sql_agent.invoke(...)` is automatically traced in LangSmith, and `gbv_batch_eval` attaches all corpus-level scores to the experiment comparison view:

```python title="run_eval.py"
from __future__ import annotations

import json
from typing import TypedDict

import group_by_vibes as gbv
from langchain.chat_models import init_chat_model
from langgraph.graph import START, StateGraph
from langsmith import Client

from evaluators import gbv_batch_eval


class SQLState(TypedDict, total=False):
    question: str
    schema: dict[str, list[str]]
    dialect: str
    sql: str


llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0)


def generate_sql(state: SQLState) -> SQLState:
    prompt = (
        f"Write a single {state.get('dialect', 'postgres')} SQL query.\n"
        f"Question: {state['question']}\n"
        f"Schema: {json.dumps(state['schema'], sort_keys=True)}"
    )
    msg = llm.invoke(prompt)
    raw = msg.content if isinstance(msg.content, str) else str(msg.content)
    return {"sql": gbv.extract_fenced_or_last_sql(raw) or raw}


# Swap this minimal graph for your existing compiled LangGraph SQL agent
sql_agent = (
    StateGraph(SQLState)
    .add_node("generate_sql", generate_sql)
    .add_edge(START, "generate_sql")
    .compile()
)

client = Client()
results = client.evaluate(
    lambda inputs: sql_agent.invoke(inputs),
    data="my-sql-golden-set",
    # Optional: add evaluators=[gbv_row_eval] from Step 3 for per-trace filtering
    summary_evaluators=[gbv_batch_eval],
    experiment_prefix="sql-agent-eval",
    max_concurrency=4,
)
print(f"Experiment: {results.experiment_name}")

# Tip: re-score an already-recorded experiment offline without re-running the LLM:
# client.evaluate("sql-agent-eval-xxxx", summary_evaluators=[gbv_batch_eval])
```

---

## Step 3 (Optional): Per-Trace Row Scores

Step 1 reports **experiment-level** scores across the entire batch. Add a single row evaluator (`evaluators=[gbv_row_eval]`) when you also want scores and `failure_reason` diagnostics attached to **each individual trace** so you can filter directly to failing queries in the LangSmith UI.

Using stateless `compute_*` / `sentence_sql_bleu` helpers ensures thread safety when LangSmith evaluates rows concurrently (`max_concurrency > 1`). Append `gbv_row_eval` to `evaluators.py` and pass `evaluators=[gbv_row_eval]` to `client.evaluate(...)`:

```python
from __future__ import annotations

from typing import Any

import group_by_vibes as gbv


def gbv_row_eval(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Emit per-trace SQL scores and failure diagnostics from one thread-safe evaluator."""
    pred = str(outputs.get("sql") or "")
    ref = str(reference_outputs["sql"])
    dialect = str(inputs.get("dialect", "postgres"))
    schema = inputs.get("schema")
    fks = inputs.get("foreign_keys")
    kw: dict[str, Any] = {
        "dialect": dialect,
        "extractor": gbv.extract_fenced_or_last_sql,
    }

    valid = gbv.compute_valid_sql_rate(
        [pred],
        [schema] if schema is not None else None,
        include_per_example=True,
        **kw,
    )
    wild = gbv.compute_wildcard_detector([pred], include_per_example=True, **kw)
    bleu = gbv.sentence_sql_bleu(pred, ref, **kw)
    em = gbv.compute_exact_matching(
        [pred],
        [ref],
        schemas=[schema] if schema is not None else None,
        foreign_keys=[fks] if fks is not None else None,
        **kw,
    )

    valid_row = valid["per_example"][0]
    wild_flag = wild["per_example"][0]
    return [
        {
            "key": "valid_sql",
            "score": valid["valid_sql_rate"],
            "comment": valid_row["failure_reason"],
        },
        {
            "key": "wildcard_detected",
            "score": None if wild_flag is None else float(wild_flag),
        },
        {"key": "sentence_sql_bleu", "score": bleu},
        {"key": "exact_match", "score": em["exact_match"]},
    ]


# Local smoke check (handles fenced SQL and flags missing columns cleanly)
row_items = gbv_row_eval(
    {"dialect": "postgres", "schema": {"users": ["id", "name"]}},
    {"sql": "```sql\nSELECT u.name FROM users u\n```"},
    {"sql": "SELECT users.name FROM users"},
)
row_scores = {item["key"]: item["score"] for item in row_items}
assert row_scores["valid_sql"] == 1.0
assert row_scores["wildcard_detected"] == 0.0
assert row_scores["sentence_sql_bleu"] is not None
assert row_scores["exact_match"] == 1.0

bad_row = gbv_row_eval(
    {"dialect": "postgres", "schema": {"users": ["id", "name"]}},
    {"sql": "SELECT missing_col FROM users"},
    {"sql": "SELECT name FROM users"},
)
assert bad_row[0]["score"] == 0.0
assert bad_row[0]["comment"] == "unknown_column"
```

!!! tip "Why Corpus `sql_bleu` Differs From Mean `sentence_sql_bleu`"
    Keep `gbv_batch_eval` (Step 1) even when you enable `gbv_row_eval` (Step 3): corpus [SQL-BLEU micro-aggregates](metrics/sql-bleu.md#corpus-micro-aggregation-vs-sentence-averages) clipped n-gram counts and brevity penalty across the whole dataset rather than averaging add-1 smoothed per-example scores.

---

## Quick Reference & Next Steps

| Key | Evaluator | Golden SQL | What It Catches |
| :--- | :--- | :---: | :--- |
| `sql_bleu` | [SQL-BLEU](metrics/sql-bleu.md) | Yes | Corpus AST n-gram overlap across the batch |
| `exact_match` | [Exact Matching](metrics/exact-matching.md) | Yes | Structural query match across clauses and joins |
| `select_f1`, `where_f1` | [Component Matching](metrics/component-matching.md) | Yes | Clause-level precision/recall regressions |
| `valid_sql_rate` | [Valid SQL Rate](measurements/valid-sql-rate.md) | No | Syntax errors, multi-statements, unknown tables/columns |
| `wildcard_rate` | [Wildcard Detector](measurements/wildcard-detector.md) | No | `SELECT *` / `table.*` projections (ignores `COUNT(*)`) |

* **Strict regression gates:** Pass `ignore_values=False`, `ignore_distinct=False`, `include_limit_value=True`, and `include_join_conditions=True` to `compute_exact_matching` / `compute_component_matching` when literal filter values, `DISTINCT`, `LIMIT` counts, or `JOIN ... ON` predicates must not drift.
* **Online production monitoring (no golden SQL):** Log reference-free Measurements (`compute_valid_sql_rate` and `compute_wildcard_detector`) onto live traces with `client.create_feedback(run.id, key=..., score=...)` to catch schema hallucinations and `SELECT *` regressions in production.
* **Pair with Execution Accuracy (`EX`):** Add a sandboxed read-only database execution evaluator alongside `group-by-vibes` in `client.evaluate(...)` whenever runtime result equivalence also needs verification.

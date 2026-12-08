"""Unit tests for `benchmark/spider2_lite_eval.py` multi-dialect pipeline and isolation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SPIDER2_EVAL_PATH = REPO_ROOT / "benchmark" / "spider2_lite_eval.py"


@pytest.fixture(scope="module")
def spider2_eval() -> ModuleType:
    """Load `benchmark/spider2_lite_eval.py` once for all tests in this module."""
    spec = importlib.util.spec_from_file_location("spider2_lite_eval", SPIDER2_EVAL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scaffold_spider2_dir(root: Path) -> Path:
    """Create a minimal local `spider2-lite/` tree covering BigQuery, Snowflake, and SQLite."""
    lite = root / "spider2-lite"
    (lite / "evaluation_suite" / "gold" / "sql").mkdir(parents=True)
    (lite / "resource" / "documents").mkdir(parents=True)

    # BigQuery DB (nested dataset subdir with DDL.csv)
    bq_dir = lite / "resource" / "databases" / "bigquery" / "ga4" / "proj.analytics"
    bq_dir.mkdir(parents=True)
    (bq_dir / "DDL.csv").write_text(
        'table_name,DDL\nevents,"CREATE TABLE `proj.analytics.events` (\n'
        '    user_pseudo_id STRING,\n    event_name STRING\n);"\n',
        encoding="utf-8",
    )

    # Snowflake DB (nested schema subdir with DDL.csv + description column)
    sf_dir = lite / "resource" / "databases" / "snowflake" / "RETAIL" / "PUBLIC"
    sf_dir.mkdir(parents=True)
    (sf_dir / "DDL.csv").write_text(
        'table_name,description,DDL\nRETAIL.PUBLIC.ORDERS,,"CREATE TABLE RETAIL.PUBLIC.ORDERS (\n'
        '    ORDER_ID NUMBER,\n    CUSTOMER_ID NUMBER\n);"\n',
        encoding="utf-8",
    )

    # SQLite DB (flat dir with DDL.csv + foreign key)
    sq_dir = lite / "resource" / "databases" / "sqlite" / "shop"
    sq_dir.mkdir(parents=True)
    (sq_dir / "DDL.csv").write_text(
        'table_name,DDL\nusers,"CREATE TABLE users (\n    id INTEGER PRIMARY KEY,\n'
        '    name TEXT\n);"\n'
        'orders,"CREATE TABLE orders (\n    id INTEGER PRIMARY KEY,\n'
        '    user_id INTEGER,\n    FOREIGN KEY (user_id) REFERENCES users (id)\n);"\n',
        encoding="utf-8",
    )

    # External knowledge doc
    (lite / "resource" / "documents" / "ga4_notes.md").write_text(
        "Use `user_pseudo_id` for distinct user counts.", encoding="utf-8"
    )

    # Tasks: 3 with gold SQL (one per dialect) + 1 without gold SQL
    tasks = [
        {
            "instance_id": "bq001",
            "db": "ga4",
            "question": "Count distinct users in events.",
            "external_knowledge": "ga4_notes.md",
        },
        {
            "instance_id": "sf001",
            "db": "RETAIL",
            "question": "List all order IDs.",
            "external_knowledge": None,
        },
        {
            "instance_id": "local001",
            "db": "shop",
            "question": "List user names who placed orders.",
            "external_knowledge": None,
        },
        {
            "instance_id": "bq999",
            "db": "ga4",
            "question": "Held-out task without public gold SQL.",
            "external_knowledge": None,
        },
    ]
    (lite / "spider2-lite.jsonl").write_text(
        "\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8"
    )

    (lite / "evaluation_suite" / "gold" / "sql" / "bq001.sql").write_text(
        "SELECT COUNT(DISTINCT user_pseudo_id) FROM `proj.analytics.events`",
        encoding="utf-8",
    )
    (lite / "evaluation_suite" / "gold" / "sql" / "sf001.sql").write_text(
        "SELECT ORDER_ID FROM RETAIL.PUBLIC.ORDERS",
        encoding="utf-8",
    )
    (lite / "evaluation_suite" / "gold" / "sql" / "local001.sql").write_text(
        "SELECT u.name FROM users u JOIN orders o ON u.id = o.user_id",
        encoding="utf-8",
    )
    return lite


def test_dialect_inference_and_schema_loading(
    spider2_eval: ModuleType, tmp_path: Path
) -> None:
    assert spider2_eval.infer_spider2_dialect("bq011") == "bigquery"
    assert spider2_eval.infer_spider2_dialect("ga003") == "bigquery"
    assert spider2_eval.infer_spider2_dialect("sf_bq159") == "snowflake"
    assert spider2_eval.infer_spider2_dialect("local264") == "sqlite"
    with pytest.raises(ValueError, match="Cannot infer Spider 2.0-Lite dialect"):
        spider2_eval.infer_spider2_dialect("unknown001")

    lite = _scaffold_spider2_dir(tmp_path)
    ddl, schema, fks = spider2_eval._load_db_resources(
        lite, dialect="sqlite", db_name="shop", max_schema_chars=60
    )
    assert "Schema truncated" in ddl
    assert set(schema) == {"users", "orders"}
    assert schema["users"] == ["id", "name"]
    assert fks == [["orders.user_id", "users.id"]]

    bq_ddl, bq_schema, _ = spider2_eval._load_db_resources(
        lite, dialect="bigquery", db_name="ga4"
    )
    assert "CREATE TABLE" in bq_ddl
    assert "proj.analytics.events" in bq_schema
    assert bq_schema["proj.analytics.events"] == ["user_pseudo_id", "event_name"]


def test_generate_vllm_resume_and_no_thinking_plus_multidialect_score(
    spider2_eval: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _scaffold_spider2_dir(tmp_path)

    captured_chat_kwargs: list[dict[str, Any]] = []
    completion_map = {
        "Count distinct users": (
            "```sql\nSELECT COUNT(DISTINCT user_pseudo_id) FROM `proj.analytics.events`\n```"
        ),
        "List all order IDs": "```sql\nSELECT ORDER_ID FROM RETAIL.PUBLIC.ORDERS\n```",
        "List user names": (
            "```sql\nSELECT u.name FROM users u JOIN orders o ON u.id = o.user_id\n```"
        ),
    }

    class FakeTokenizer:
        chat_template = "mock-template"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            **kwargs: Any,
        ) -> str:
            assert tokenize is False and add_generation_prompt is True
            captured_chat_kwargs.append(dict(kwargs))
            return messages[0]["content"]

        def encode(self, prompt: str, *, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            for idx, key in enumerate(completion_map):
                if key in prompt:
                    return [idx + 1, 10, 11]
            return [99, 10, 11]

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def get_tokenizer(self) -> FakeTokenizer:
            return FakeTokenizer()

        def generate(
            self, prompts: list[dict[str, list[int]]], _params: list[Any]
        ) -> list[Any]:
            keys = list(completion_map.values())
            outs = []
            for p in prompts:
                code = p["prompt_token_ids"][0]
                text = keys[code - 1] if 1 <= code <= len(keys) else "```sql\nSELECT 1\n```"
                outs.append(
                    SimpleNamespace(
                        outputs=[SimpleNamespace(text=text, finish_reason="stop")]
                    )
                )
            return outs

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    out_jsonl = tmp_path / "spider2_out.jsonl"
    rc = spider2_eval.main(
        [
            "generate",
            "--output",
            str(out_jsonl),
            "--spider2-dir",
            str(tmp_path),
            "--backend",
            "vllm",
            "--batch-size",
            "2",
            "--max-model-len",
            "4096",
            "--prefix-caching",
            "--no-enable-thinking",
            "--model",
            "mock/model",
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    # Only the 3 public-gold tasks should be emitted when --gold-only (default) is active
    assert len(rows) == 3
    assert {r["instance_id"] for r in rows} == {"bq001", "sf001", "local001"}
    assert all(r["enable_thinking"] is False for r in rows)
    assert captured_chat_kwargs == [{"enable_thinking": False}] * 3

    # Resume when all rows already completed is a clean no-op
    rc_resume = spider2_eval.main(
        [
            "generate",
            "--output",
            str(out_jsonl),
            "--spider2-dir",
            str(tmp_path),
            "--backend",
            "vllm",
            "--resume",
            "--model",
            "mock/model",
        ]
    )
    assert rc_resume == 0

    # Score multi-dialect JSONL in a fresh subprocess with zero ML imports
    score_json = tmp_path / "spider2_scores.json"
    score_cmd = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('s2', {str(SPIDER2_EVAL_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"rc = mod.main(['score', '--input', {str(out_jsonl)!r}, "
        f"'--output', {str(score_json)!r}])\n"
        "assert rc == 0\n"
        "bad = {'torch', 'transformers', 'datasets', 'huggingface_hub', 'vllm'} "
        "& set(sys.modules)\n"
        "assert not bad, f'Unexpected ML imports: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", score_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    report = json.loads(score_json.read_text(encoding="utf-8"))
    assert report["metadata"]["dialect"] == "multi"
    assert report["metadata"]["dialects"] == ["bigquery", "snowflake", "sqlite"]
    assert report["overall"]["valid_sql_rate"] == 1.0
    assert report["overall"]["exact_match"] == 1.0
    for d in ("bigquery", "snowflake", "sqlite"):
        assert report["by_dialect"][d]["valid_sql_rate"]["valid_sql_rate"] == 1.0
        assert report["by_dialect"][d]["exact_matching"]["exact_match"] == 1.0


def test_sync_benchmark_and_sync_docs_support_spider2_lite(
    spider2_eval: ModuleType, tmp_path: Path
) -> None:
    sync_examples_path = (
        REPO_ROOT / ".agents" / "skills" / "sync-benchmark" / "scripts" / "sync_examples.py"
    )
    sync_docs_path = (
        REPO_ROOT / ".agents" / "skills" / "sync-docs" / "scripts" / "sync_docs.py"
    )
    spec_ex = importlib.util.spec_from_file_location("sync_ex_s2", sync_examples_path)
    assert spec_ex is not None and spec_ex.loader is not None
    sync_ex = importlib.util.module_from_spec(spec_ex)
    sys.modules["sync_ex_s2"] = sync_ex
    spec_ex.loader.exec_module(sync_ex)

    spec_docs = importlib.util.spec_from_file_location("sync_docs_s2", sync_docs_path)
    assert spec_docs is not None and spec_docs.loader is not None
    sync_docs = importlib.util.module_from_spec(spec_docs)
    sys.modules["sync_docs_s2"] = sync_docs
    spec_docs.loader.exec_module(sync_docs)

    # Verify audit passes on the real repo and covers spider2_lite_eval.py
    assert sync_ex.cmd_audit(REPO_ROOT) == 0

    # Render a Spider 2.0-Lite cohort block and confirm sync_docs parses & syncs it cleanly
    rows = [
        {
            "question_id": 0,
            "instance_id": "bq001",
            "db_id": "ga4",
            "dialect": "bigquery",
            "question": "Count users",
            "schema": {"proj.analytics.events": ["user_pseudo_id"]},
            "foreign_keys": [],
            "gold_sql": "SELECT COUNT(DISTINCT user_pseudo_id) FROM `proj.analytics.events`",
            "raw_completion": (
                "```sql\nSELECT COUNT(DISTINCT user_pseudo_id) FROM `proj.analytics.events`\n```"
            ),
            "truncated": False,
            "model": "mock/model-a",
            "enable_thinking": False,
        },
        {
            "question_id": 1,
            "instance_id": "local001",
            "db_id": "shop",
            "dialect": "sqlite",
            "question": "List ids",
            "schema": {"users": ["id"]},
            "foreign_keys": [],
            "gold_sql": "SELECT id FROM users",
            "raw_completion": "```sql\nSELECT id FROM users\n```",
            "truncated": False,
            "model": "mock/model-a",
            "enable_thinking": False,
        },
    ]
    jsonl_path = tmp_path / "spider2_lite_mock.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    score_path = tmp_path / "spider2_lite_mock_scores.json"
    rc = spider2_eval.main(["score", "--input", str(jsonl_path), "--output", str(score_path)])
    assert rc == 0
    scores = json.loads(score_path.read_text(encoding="utf-8"))

    run_obj = sync_ex.ScoredRun(
        stem="spider2_lite_mock",
        jsonl_path=Path("benchmark/logs/spider2_lite_mock.jsonl"),
        score_path=Path("benchmark/logs/spider2_lite_mock_scores.json"),
        model="mock/model-a (thinking off)",
        dialect="multi",
        num_rows=2,
        rows=rows,
        scores=scores,
        benchmark="spider2-lite",
    )
    rendered_s2 = "\n".join(sync_ex._render_spider2_cohort_report("multi", 2, [run_obj]))
    assert "## Spider 2.0-Lite Comparative Evaluation Report" in rendered_s2
    assert "### Breakdown by Dialect" in rendered_s2
    assert "`bigquery`" in rendered_s2 and "`sqlite`" in rendered_s2

    parsed_s2 = sync_docs.parse_spider2_report_tables(rendered_s2)
    assert parsed_s2 is not None
    assert "mock/model-a (thinking off)" in parsed_s2.headline_table
    assert parsed_s2.dialect_table is not None
    assert "`bigquery`" in parsed_s2.dialect_table


def test_spider2_vllm_qwen4_python_chat_template_and_flag_validation(
    spider2_eval: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = spider2_eval.build_parser()
    for bad_argv in (
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--language-model-only"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--kv-cache-dtype", "fp8"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--gpu-memory-utilization", "0.9"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--gpu-memory-utilization", "0.0"],
        ["generate", "--output", "o.jsonl", "--backend", "hf", "--max-num-seqs", "128"],
        ["generate", "--output", "o.jsonl", "--backend", "vllm", "--max-num-seqs", "0"],
    ):
        with pytest.raises(ValueError):
            spider2_eval.run_generate(parser.parse_args(bad_argv))

    _scaffold_spider2_dir(tmp_path)
    calls: list[dict[str, Any]] = []
    seen_llm_kwargs: dict[str, Any] = {}

    class FakeQwen4Tokenizer:
        chat_template = None

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool = True,
            tokenize: bool = False,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            preserve_thinking: bool | None = True,
        ) -> list[int] | str:
            calls.append(
                {
                    "tokenize": tokenize,
                    "enable_thinking": enable_thinking,
                    "add_generation_prompt": add_generation_prompt,
                    "reasoning_effort": reasoning_effort,
                    "preserve_thinking": preserve_thinking,
                }
            )
            if not tokenize:
                return messages[0]["content"]
            return [248045, 846, 198]

        def encode(self, _prompt: str, *, add_special_tokens: bool = True) -> list[int]:
            raise AssertionError("Qwen4 Python encoder path should not call tokenizer.encode")

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            seen_llm_kwargs.update(kwargs)

        def get_tokenizer(self) -> FakeQwen4Tokenizer:
            return FakeQwen4Tokenizer()

        def generate(self, prompts: list[dict[str, list[int]]], _params: list[Any]) -> list[Any]:
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text="```sql\nSELECT 1\n```", finish_reason="stop")]
                )
                for _ in prompts
            ]

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    out_jsonl = tmp_path / "spider2_qwen4.jsonl"
    rc = spider2_eval.main(
        [
            "generate",
            "--output",
            str(out_jsonl),
            "--spider2-dir",
            str(tmp_path),
            "--backend",
            "vllm",
            "--trust-remote-code",
            "--language-model-only",
            "--kv-cache-dtype",
            "fp8",
            "--gpu-memory-utilization",
            "0.92",
            "--max-num-seqs",
            "128",
            "--no-enable-thinking",
            "--model",
            "Qwen/Qwen4-35B-A3B",
        ]
    )
    assert rc == 0
    assert seen_llm_kwargs == {
        "model": "Qwen/Qwen4-35B-A3B",
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "language_model_only": True,
        "kv_cache_dtype": "fp8",
        "gpu_memory_utilization": 0.92,
        "max_num_seqs": 128,
    }
    assert len(calls) == 3
    assert all(c["tokenize"] is True and c["enable_thinking"] is False for c in calls)


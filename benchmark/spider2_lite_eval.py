"""Isolated reference benchmark CLI for `Spider 2.0-Lite` multi-dialect evaluation.

Covers the 256 public-gold tasks (148 BigQuery, 84 Snowflake, 24 SQLite) from
`xlang-ai/Spider2` (`spider2-lite/`), with optional `--no-gold-only` support for
all 547 tasks. Requires only core `group-by-vibes` for `score`; ML/HF packages
(`examples` extra) are imported lazily inside `generate`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import inspect
import io
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from group_by_vibes import __version__ as gbv_version
from group_by_vibes import (
    compute_component_matching,
    compute_exact_matching,
    compute_sql_bleu,
    compute_valid_sql_rate,
    compute_wildcard_detector,
    extract_fenced_or_last_sql,
    normalize_dialect,
)
from group_by_vibes.dialects import primary_identifier_delimiter

SPIDER2_ARCHIVE_URL = "https://github.com/xlang-ai/Spider2/archive/refs/heads/main.tar.gz"

_CSV_FIELD_LIMIT = sys.maxsize
while _CSV_FIELD_LIMIT > 0:
    try:
        csv.field_size_limit(_CSV_FIELD_LIMIT)
        break
    except OverflowError:
        _CSV_FIELD_LIMIT //= 10
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "group-by-vibes" / "spider2-lite"
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_VLLM_CHUNK_SIZE = 32
DEFAULT_MAX_SCHEMA_CHARS = 24_000
MODEL_PRESETS: dict[str, str] = {
    "qwen-3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "finer-sql-3b": "griffith-bigdata/FINER-SQL-3B-v2",
}

SUPPORTED_DIALECTS: dict[str, str] = {
    "bigquery": "BigQuery (GoogleSQL)",
    "snowflake": "Snowflake",
    "sqlite": "SQLite",
}

DEFAULT_PROMPT_TEMPLATE = (
    "Task Overview:\n"
    "You are a data science expert. Below, you are provided with a database schema and a natural "
    "language question. Your task is to understand the schema and generate a valid {engine} SQL "
    "query to answer the question.\n\n"
    "Database Engine:\n"
    "{engine}\n\n"
    "Database Schema:\n"
    "{schema}\n"
    "{knowledge_block}\n"
    "Question:\n"
    "{question}\n\n"
    "Instructions:\n"
    "- Make sure you only output the information that is asked in the question.\n"
    "- Use valid {engine} syntax and exact table and column identifiers from the schema.\n"
    "- The generated query should return all of the information asked in the question without any "
    "missing or extra information.\n\n"
    "Output Format:\n"
    "In your final response, enclose the final SQL query in a ```sql code block."
)


def infer_spider2_dialect(instance_id: str) -> str:
    """Infer canonical `group-by-vibes` dialect from a Spider 2.0-Lite `instance_id`."""
    low = instance_id.strip().lower()
    if low.startswith(("bq", "ga")):
        return "bigquery"
    if low.startswith("sf"):
        return "snowflake"
    if low.startswith("local"):
        return "sqlite"
    raise ValueError(
        f"Cannot infer Spider 2.0-Lite dialect from instance_id={instance_id!r}; "
        "expected prefix 'bq'/'ga' (bigquery), 'sf' (snowflake), or 'local' (sqlite)."
    )


def _resolve_spider2_lite_root(spider2_dir: str | None) -> Path:
    """Locate or download and cache the `spider2-lite/` directory from `xlang-ai/Spider2`."""
    if spider2_dir is not None:
        base = Path(spider2_dir).expanduser().resolve()
        if (base / "spider2-lite.jsonl").is_file():
            return base
        nested = base / "spider2-lite"
        if (nested / "spider2-lite.jsonl").is_file():
            return nested
        raise FileNotFoundError(
            f"Could not find `spider2-lite.jsonl` under {base} or {nested}."
        )

    cache_root = Path(
        os.environ.get("GROUP_BY_VIBES_SPIDER2_CACHE", str(DEFAULT_CACHE_DIR))
    ).expanduser()
    if (cache_root / "spider2-lite.jsonl").is_file():
        return cache_root

    cache_root.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading Spider 2.0-Lite resources from {SPIDER2_ARCHIVE_URL} to {cache_root}...",
        file=sys.stderr,
        flush=True,
    )
    with urllib.request.urlopen(SPIDER2_ARCHIVE_URL, timeout=120) as resp:
        archive_bytes = resp.read()

    marker = "/spider2-lite/"
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            idx = member.name.find(marker)
            if idx == -1 or not member.isfile():
                continue
            rel = member.name[idx + len(marker) :]
            if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                continue
            # Keep JSONL, schemas (`resource/databases`), docs (`resource/documents`), gold SQLs
            if not (
                rel == "spider2-lite.jsonl"
                or rel.startswith("resource/databases/")
                or rel.startswith("resource/documents/")
                or rel.startswith("evaluation_suite/gold/sql/")
            ):
                continue
            dest = cache_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is not None:
                dest.write_bytes(extracted.read())

    if not (cache_root / "spider2-lite.jsonl").is_file():
        raise RuntimeError(
            f"Failed to extract `spider2-lite.jsonl` from {SPIDER2_ARCHIVE_URL} into {cache_root}."
        )
    return cache_root


def _format_ident(name: str, dialect: str) -> str:
    norm_dialect = normalize_dialect(dialect)
    open_q, close_q = primary_identifier_delimiter(norm_dialect)
    special_chars = {".", open_q, close_q, '"', "`", "[", "]"}
    if any(ch.isspace() for ch in name) or any(ch in name for ch in special_chars):
        escaped = name.replace(close_q, close_q * 2)
        return f"{open_q}{escaped}{close_q}"
    return name


def _extract_ddl_schema_and_fks(
    ddl: str,
    *,
    dialect: str,
    fallback_table: str | None = None,
) -> tuple[dict[str, list[str]], list[list[str]]]:
    """Parse `CREATE TABLE` DDL into `{table: [columns]}` and deduplicated FK pairs."""
    norm_dialect = normalize_dialect(dialect)
    schema: dict[str, list[str]] = {}
    pairs: set[tuple[str, str]] = set()

    def full_table_name(node: exp.Expr | None) -> str:
        if isinstance(node, exp.Table):
            parts = [p for p in (node.catalog, node.db, node.name) if p]
            return ".".join(parts)
        return str(node) if node is not None else ""

    try:
        statements = sqlglot.parse(ddl, read=norm_dialect)
    except Exception:
        return schema, []

    for stmt in statements:
        if not isinstance(stmt, exp.Create) or not isinstance(stmt.this, exp.Schema):
            continue
        tbl_name = full_table_name(stmt.this.this) or (fallback_table or "")
        cols = [
            col.name
            for col in stmt.this.expressions
            if isinstance(col, exp.ColumnDef) and col.name
        ]
        if tbl_name:
            schema[tbl_name] = cols

        if not tbl_name:
            continue
        for fk in stmt.this.find_all(exp.ForeignKey):
            ref = fk.args.get("reference")
            if isinstance(ref, exp.Reference) and isinstance(ref.this, exp.Schema):
                parent_tbl = full_table_name(ref.this.this)
                child_cols = [
                    c.name for c in fk.expressions if isinstance(c, exp.Identifier) and c.name
                ]
                parent_cols = [
                    c.name
                    for c in ref.this.expressions
                    if isinstance(c, exp.Identifier) and c.name
                ]
                if parent_tbl and len(child_cols) == len(parent_cols) and len(child_cols) > 0:
                    for cc, pc in zip(child_cols, parent_cols, strict=True):
                        pairs.add(
                            (
                                f"{_format_ident(tbl_name, norm_dialect)}."
                                f"{_format_ident(cc, norm_dialect)}",
                                f"{_format_ident(parent_tbl, norm_dialect)}."
                                f"{_format_ident(pc, norm_dialect)}",
                            )
                        )

        for col_def in stmt.this.expressions:
            if not isinstance(col_def, exp.ColumnDef) or not col_def.name:
                continue
            for constraint in col_def.constraints:
                if not isinstance(constraint, exp.ColumnConstraint):
                    continue
                kind = constraint.kind
                if isinstance(kind, exp.Reference) and isinstance(kind.this, exp.Schema):
                    parent_tbl = full_table_name(kind.this.this)
                    parent_cols = [
                        c.name
                        for c in kind.this.expressions
                        if isinstance(c, exp.Identifier) and c.name
                    ]
                    if parent_tbl and len(parent_cols) == 1:
                        pairs.add(
                            (
                                f"{_format_ident(tbl_name, norm_dialect)}."
                                f"{_format_ident(col_def.name, norm_dialect)}",
                                f"{_format_ident(parent_tbl, norm_dialect)}."
                                f"{_format_ident(parent_cols[0], norm_dialect)}",
                            )
                        )

    return schema, [[a, b] for a, b in sorted(pairs)]


def _load_db_resources(
    spider2_lite_root: Path,
    *,
    dialect: str,
    db_name: str,
    max_schema_chars: int | None = DEFAULT_MAX_SCHEMA_CHARS,
) -> tuple[str, dict[str, list[str]], list[list[str]]]:
    """Load DDL prompt text, `{table: [columns]}` schema dict, and FK pairs for one Spider 2 DB."""
    db_dir = spider2_lite_root / "resource" / "databases" / dialect / db_name
    if not db_dir.is_dir():
        return "", {}, []

    ddl_blocks: list[str] = []
    schema: dict[str, list[str]] = {}
    fk_set: set[tuple[str, str]] = set()

    # 1. Read all DDL.csv files (recursively across BigQuery dataset / Snowflake schema subdirs)
    for ddl_csv in sorted(db_dir.rglob("DDL.csv")):
        rel_prefix = ""
        if ddl_csv.parent != db_dir:
            rel_prefix = ".".join(ddl_csv.parent.relative_to(db_dir).parts)
        with ddl_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ddl_text = (row.get("DDL") or row.get("ddl") or "").strip()
                raw_tbl = (row.get("table_name") or "").strip()
                if raw_tbl and rel_prefix and "." not in raw_tbl:
                    full_tbl = f"{rel_prefix}.{raw_tbl}"
                else:
                    full_tbl = raw_tbl
                if ddl_text:
                    ddl_blocks.append(ddl_text)
                    parsed_schema, parsed_fks = _extract_ddl_schema_and_fks(
                        ddl_text,
                        dialect=dialect,
                        fallback_table=full_tbl or None,
                    )
                    for tbl_key, cols in parsed_schema.items():
                        schema[tbl_key] = cols
                        # Also register qualified key with parent dataset/schema prefix if absent
                        if rel_prefix and "." not in tbl_key:
                            schema[f"{rel_prefix}.{tbl_key}"] = cols
                    for a, b in parsed_fks:
                        fk_set.add((a, b))

    # 2. Supplement schema dict (and fallback DDL) from per-table metadata JSON files
    for json_path in sorted(db_dir.rglob("*.json")):
        try:
            meta = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        col_names = meta.get("column_names")
        if not isinstance(col_names, list) or not col_names:
            continue
        cols_clean = [str(c) for c in col_names if c]
        tbl_fullname = str(meta.get("table_fullname") or meta.get("table_name") or json_path.stem)
        if tbl_fullname not in schema:
            schema[tbl_fullname] = cols_clean
        if not ddl_blocks:
            col_types = meta.get("column_types") or []
            col_lines = []
            for idx, cname in enumerate(cols_clean):
                ctype = str(col_types[idx]) if idx < len(col_types) else "TEXT"
                col_lines.append(f"    {cname} {ctype}")
            ddl_blocks.append(f"CREATE TABLE {tbl_fullname} (\n" + ",\n".join(col_lines) + "\n);")

    full_ddl = "\n\n".join(ddl_blocks)
    if max_schema_chars is not None and len(full_ddl) > max_schema_chars:
        marker = "\n\n-- [Schema truncated to fit prompt budget] --"
        budget = max(0, max_schema_chars - len(marker))
        full_ddl = full_ddl[:budget].rstrip() + marker

    return full_ddl, schema, [[a, b] for a, b in sorted(fk_set)]


def _load_external_knowledge(spider2_lite_root: Path, filename: str | None) -> str:
    """Load optional external knowledge markdown document for a Spider 2.0-Lite task."""
    if not filename:
        return ""
    doc_path = spider2_lite_root / "resource" / "documents" / filename
    if not doc_path.is_file():
        return ""
    return doc_path.read_text(encoding="utf-8", errors="replace").strip()


def _load_spider2_lite_tasks(
    spider2_lite_root: Path,
    *,
    dialect_filter: str = "all",
    gold_only: bool = True,
) -> list[dict[str, Any]]:
    """Load Spider 2.0-Lite tasks with inferred dialect and optional public gold SQL."""
    jsonl_path = spider2_lite_root / "spider2-lite.jsonl"
    gold_dir = spider2_lite_root / "evaluation_suite" / "gold" / "sql"
    tasks: list[dict[str, Any]] = []

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            instance_id = str(item["instance_id"])
            dialect = infer_spider2_dialect(instance_id)
            if dialect_filter != "all" and dialect != dialect_filter:
                continue
            gold_path = gold_dir / f"{instance_id}.sql"
            has_gold = gold_path.is_file()
            if gold_only and not has_gold:
                continue
            gold_sql = (
                gold_path.read_text(encoding="utf-8", errors="replace").strip()
                if has_gold
                else ""
            )
            tasks.append(
                {
                    "instance_id": instance_id,
                    "db_id": str(item["db"]),
                    "dialect": dialect,
                    "question": str(item["question"]),
                    "external_knowledge": item.get("external_knowledge"),
                    "gold_sql": gold_sql,
                }
            )

    tasks.sort(key=lambda r: (r["dialect"], r["instance_id"]))
    for idx, row in enumerate(tasks):
        row["question_id"] = idx
    return tasks


def _coerce_row_foreign_keys(
    rows: Sequence[dict[str, Any]],
) -> list[list[tuple[str, str]] | None]:
    out: list[list[tuple[str, str]] | None] = []
    for row in rows:
        raw_fks = row.get("foreign_keys")
        if raw_fks is None:
            out.append(None)
        else:
            out.append([(str(pair[0]), str(pair[1])) for pair in raw_fks])
    return out


def _proportional_counts(
    rows_by_group: dict[str, list[dict[str, Any]]],
    sample_size: int,
) -> dict[str, int]:
    total = sum(len(items) for items in rows_by_group.values())
    if sample_size <= 0 or sample_size > total:
        raise ValueError(f"`sample_size` must be between 1 and {total}, got {sample_size}.")

    raw_quotas = {k: (len(v) * sample_size) / total for k, v in rows_by_group.items()}
    counts = {k: int(q) for k, q in raw_quotas.items()}
    remainder = sample_size - sum(counts.values())
    for k in sorted(raw_quotas, key=lambda name: raw_quotas[name] - counts[name], reverse=True):
        if remainder == 0:
            break
        if counts[k] < len(rows_by_group[k]):
            counts[k] += 1
            remainder -= 1
    return counts


def _stratified_sample(
    questions: Sequence[dict[str, Any]],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample tasks proportionally across dialects."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in questions:
        group_key = str(row.get("dialect") or "unknown")
        by_group[group_key].append(row)

    counts = _proportional_counts(by_group, sample_size)
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for group_key in sorted(by_group):
        pool = sorted(by_group[group_key], key=lambda item: str(item["instance_id"]))
        sampled.extend(rng.sample(pool, counts[group_key]))
    return sampled


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _format_prompt(
    *,
    engine: str,
    ddl: str,
    question: str,
    external_knowledge_text: str,
) -> str:
    knowledge_block = (
        f"\nExternal Knowledge:\n{external_knowledge_text}\n"
        if external_knowledge_text
        else ""
    )
    return DEFAULT_PROMPT_TEMPLATE.format(
        engine=engine,
        schema=ddl,
        knowledge_block=knowledge_block,
        question=question,
    )


def _resolve_model(model: str) -> str:
    return MODEL_PRESETS.get(model, model)


def _has_python_chat_template(tokenizer: Any) -> bool:
    """Return True for tokenizers using Python chat encoding without a Jinja `chat_template`."""
    if getattr(tokenizer, "chat_template", None):
        return False
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return False
    try:
        params = inspect.signature(apply_fn).parameters
    except (TypeError, ValueError):
        return False
    return any(
        name in params for name in ("reasoning_effort", "enable_thinking", "preserve_thinking")
    )


def _build_chat_prompt(
    tokenizer: Any,
    prompt_text: str,
    *,
    enable_thinking: bool | None = None,
) -> str:
    if _has_python_chat_template(tokenizer):
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                **kwargs,
            )
        )
    if getattr(tokenizer, "chat_template", None):
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        template = getattr(tokenizer, "chat_template", "") or ""
        template_str = template if isinstance(template, str) else str(template)
        if enable_thinking is False:
            if "reasoning_effort" in template_str and "enable_thinking" not in template_str:
                kwargs["reasoning_effort"] = "none"
            else:
                kwargs["enable_thinking"] = False
        elif enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        prompt = str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                **kwargs,
            )
        )
        if (
            enable_thinking is False
            and "<|message_model|>" in template_str
            and "<|content_text|>" in template_str
            and not prompt.endswith("<|message_model|><|content_text|>")
        ):
            prompt += "<|message_model|><|content_text|>"
        return prompt
    return prompt_text


def _eos_token_ids(obj: Any) -> set[int]:
    raw = getattr(obj, "eos_token_id", None)
    if raw is None or isinstance(raw, bool):
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(tok) for tok in raw}


def _resolve_pad_token_id(tokenizer: Any) -> int | None:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is not None and not isinstance(pad, bool):
        return int(pad)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None or isinstance(eos, bool):
        return None
    if isinstance(eos, int):
        return eos
    for tok in eos:
        return int(tok)
    return None


def _trim_and_check_truncated(
    gen_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_ids: set[int],
    pad_token_id: int | None,
) -> tuple[list[int], bool]:
    ids = [int(tok) for tok in gen_ids]
    if eos_ids:
        for idx, tok in enumerate(ids):
            if tok in eos_ids:
                return ids[:idx], False
    if pad_token_id is not None:
        while ids and ids[-1] == pad_token_id:
            ids.pop()
    return ids, len(ids) >= max_new_tokens


def _chunked(items: Sequence[Any], size: int) -> list[list[Any]]:
    if size < 1:
        raise ValueError(f"`batch_size` must be >= 1, got {size}.")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _prepare_resume_state(
    path: Path,
    *,
    expected_model: str,
    expected_dialect: str,
) -> set[str]:
    """Read completed `instance_id` entries from JSONL, validating metadata and repairing tail."""
    if not path.is_file():
        return set()

    raw_lines = path.read_bytes().splitlines(keepends=True)
    completed: set[str] = set()
    pos = 0
    last_valid_end = 0
    needs_truncate = False

    for idx, raw_line in enumerate(raw_lines):
        line_end = pos + len(raw_line)
        stripped = raw_line.strip()
        if not stripped:
            pos = line_end
            continue
        try:
            obj = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if any(later.strip() for later in raw_lines[idx + 1 :]):
                raise ValueError(f"Corrupt JSONL line {idx + 1} in {path}: {exc}") from exc
            print(
                f"Warning: discarding incomplete trailing JSONL line {idx + 1} in {path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            needs_truncate = True
            break

        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object on line {idx + 1} in {path}.")
        row_model = obj.get("model")
        if row_model is not None and str(row_model) != expected_model:
            raise ValueError(
                f"Cannot resume {path}: existing model {row_model!r} != {expected_model!r}."
            )
        row_dialect = obj.get("dialect")
        if (
            expected_dialect != "all"
            and row_dialect is not None
            and normalize_dialect(str(row_dialect)) != expected_dialect
        ):
            raise ValueError(
                f"Cannot resume {path}: existing dialect {row_dialect!r} != {expected_dialect!r}."
            )
        if "instance_id" in obj:
            completed.add(str(obj["instance_id"]))
        last_valid_end = line_end
        pos = line_end

    if needs_truncate:
        with path.open("r+b") as fh:
            fh.truncate(last_valid_end)

    if path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                with path.open("ab") as afh:
                    afh.write(b"\n")

    return completed


def _build_record(
    *,
    row: dict[str, Any],
    schema: dict[str, list[str]],
    foreign_keys: list[list[str]],
    raw_completion: str,
    truncated: bool,
    seed: int,
    model_id: str,
    sqlglot_ver: str,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "question_id": row["question_id"],
        "instance_id": str(row["instance_id"]),
        "db_id": str(row["db_id"]),
        "dialect": str(row["dialect"]),
        "question": str(row["question"]),
        "external_knowledge": row.get("external_knowledge"),
        "schema": schema,
        "foreign_keys": foreign_keys,
        "gold_sql": str(row.get("gold_sql") or ""),
        "raw_completion": raw_completion,
        "truncated": truncated,
        "seed": seed,
        "model": model_id,
        "extractor": "extract_fenced_or_last_sql",
        "group_by_vibes_version": gbv_version,
        "sqlglot_version": sqlglot_ver,
    }
    if enable_thinking is not None:
        record["enable_thinking"] = enable_thinking
    return record


def _load_hf_model(
    auto_model_cls: Any,
    model_id: str,
    *,
    dtype_val: Any,
    device_map: str | None = None,
    trust_remote_code: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {}
    if device_map is not None:
        kwargs["device_map"] = device_map
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    try:
        return auto_model_cls.from_pretrained(model_id, dtype=dtype_val, **kwargs)
    except TypeError:
        return auto_model_cls.from_pretrained(model_id, torch_dtype=dtype_val, **kwargs)


BatchResults = list[tuple[dict[str, Any], str, bool]]


def _create_hf_batch_iterator(
    *,
    pending: Sequence[dict[str, Any]],
    raw_prompts: Sequence[str],
    model_id: str,
    max_new_tokens: int,
    batch_size: int,
    dtype_name: str,
    enable_thinking: bool | None = None,
    trust_remote_code: bool = False,
) -> Iterator[tuple[BatchResults, float]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "`generate` requires the `examples` extras: `uv sync --extra examples`."
        ) from exc

    dtype_map: dict[str, Any] = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "auto": "auto",
    }
    dtype_val = dtype_map[dtype_name]

    tok_kwargs: dict[str, Any] = {"trust_remote_code": True} if trust_remote_code else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    pad_token_id = _resolve_pad_token_id(tokenizer)
    if batch_size > 1:
        if pad_token_id is None:
            raise ValueError(
                f"Model {model_id!r} has neither pad_token_id nor eos_token_id; "
                "cannot pad for `--batch-size > 1`."
            )
        tokenizer.padding_side = "left"
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token_id = pad_token_id

    if torch.cuda.is_available():
        model = _load_hf_model(
            AutoModelForCausalLM,
            model_id,
            dtype_val=dtype_val,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = _load_hf_model(
            AutoModelForCausalLM,
            model_id,
            dtype_val=dtype_val,
            trust_remote_code=trust_remote_code,
        ).to(device)
    model.eval()

    eos_ids = _eos_token_ids(tokenizer) | _eos_token_ids(getattr(model, "generation_config", None))
    add_special_tokens = not bool(getattr(tokenizer, "chat_template", None))
    chunks = _chunked(list(zip(pending, raw_prompts, strict=True)), batch_size)

    def _iterate() -> Iterator[tuple[BatchResults, float]]:
        for batch in chunks:
            t0 = time.monotonic()
            chat_prompts = [
                _build_chat_prompt(tokenizer, prompt_text, enable_thinking=enable_thinking)
                for _, prompt_text in batch
            ]
            inputs = tokenizer(
                chat_prompts,
                return_tensors="pt",
                padding=len(batch) > 1,
                add_special_tokens=add_special_tokens,
            ).to(model.device)
            prompt_len = int(inputs["input_ids"].shape[1])

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_token_id,
                )

            elapsed = time.monotonic() - t0
            results: BatchResults = []
            for row_idx, (row, _) in enumerate(batch):
                raw_seq = generated[row_idx][prompt_len:]
                seq_ids = raw_seq.tolist() if hasattr(raw_seq, "tolist") else list(raw_seq)
                trimmed_ids, truncated = _trim_and_check_truncated(
                    seq_ids,
                    max_new_tokens=max_new_tokens,
                    eos_ids=eos_ids,
                    pad_token_id=pad_token_id,
                )
                raw_completion = tokenizer.decode(trimmed_ids, skip_special_tokens=True)
                results.append((row, raw_completion, truncated))
            yield results, elapsed

    return _iterate()


def _create_vllm_batch_iterator(
    *,
    pending: Sequence[dict[str, Any]],
    raw_prompts: Sequence[str],
    model_id: str,
    max_new_tokens: int,
    chunk_size: int,
    dtype_name: str,
    max_model_len: int | None,
    prefix_caching: bool | None,
    seed: int,
    enable_thinking: bool | None = None,
    trust_remote_code: bool = False,
    language_model_only: bool = False,
    kv_cache_dtype: str | None = None,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
) -> Iterator[tuple[BatchResults, float]]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "`--backend vllm` requires `vllm` (e.g. `pip install vllm` for GPU "
            "or `pip install vllm-tpu` for TPU)."
        ) from exc

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": dtype_name,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len
    if prefix_caching is not None:
        llm_kwargs["enable_prefix_caching"] = prefix_caching
    if trust_remote_code:
        llm_kwargs["trust_remote_code"] = True
    if language_model_only:
        llm_kwargs["language_model_only"] = True
    if kv_cache_dtype is not None:
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    if gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = max_num_seqs

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    use_python_template = _has_python_chat_template(tokenizer)
    add_special_tokens = not bool(getattr(tokenizer, "chat_template", None))

    prepared_items: list[tuple[dict[str, Any], list[int], int]] = []
    for row, prompt_text in zip(pending, raw_prompts, strict=True):
        if use_python_template:
            chat_kwargs: dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": True,
            }
            if enable_thinking is not None:
                chat_kwargs["enable_thinking"] = enable_thinking
            raw_encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                **chat_kwargs,
            )
            if isinstance(raw_encoded, dict) or hasattr(raw_encoded, "get"):
                raw_ids = raw_encoded["input_ids"]
                if raw_ids and isinstance(raw_ids[0], (list, tuple)):
                    raw_ids = raw_ids[0]
            else:
                raw_ids = raw_encoded
        else:
            chat_prompt = _build_chat_prompt(
                tokenizer, prompt_text, enable_thinking=enable_thinking
            )
            raw_ids = tokenizer.encode(chat_prompt, add_special_tokens=add_special_tokens)
        token_ids = [int(tok) for tok in raw_ids]
        effective_max_tokens = max_new_tokens
        if max_model_len is not None:
            remaining = max_model_len - len(token_ids)
            if remaining < 1:
                raise ValueError(
                    f"Prompt for instance_id={row['instance_id']} has {len(token_ids)} tokens, "
                    f"exceeding `--max-model-len {max_model_len}`. Lower `--max-schema-chars` "
                    "or increase `--max-model-len`."
                )
            effective_max_tokens = min(max_new_tokens, remaining)
        prepared_items.append((row, token_ids, effective_max_tokens))

    chunks = _chunked(prepared_items, chunk_size)

    def _iterate() -> Iterator[tuple[BatchResults, float]]:
        for chunk in chunks:
            t0 = time.monotonic()
            token_prompts = [{"prompt_token_ids": token_ids} for _, token_ids, _ in chunk]
            sampling_params = [
                SamplingParams(
                    temperature=0.0,
                    max_tokens=eff_max,
                    seed=seed,
                    skip_special_tokens=True,
                )
                for _, _, eff_max in chunk
            ]
            outputs = llm.generate(token_prompts, sampling_params)
            elapsed = time.monotonic() - t0
            results: BatchResults = []
            for (row, _, _), out in zip(chunk, outputs, strict=True):
                if not getattr(out, "outputs", None):
                    raise RuntimeError(
                        f"vLLM returned no completions for instance_id={row['instance_id']}."
                    )
                first = out.outputs[0]
                results.append((row, str(first.text), first.finish_reason == "length"))
            yield results, elapsed

    return _iterate()


def run_generate(args: argparse.Namespace) -> int:
    """Load Spider 2.0-Lite tasks, build dialect-aware prompts, run inference, and flush JSONL."""
    if args.max_new_tokens < 1:
        raise ValueError(f"`--max-new-tokens` must be >= 1, got {args.max_new_tokens}.")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError(f"`--batch-size` must be >= 1, got {args.batch_size}.")
    if args.max_model_len is not None and args.max_model_len < 1:
        raise ValueError(f"`--max-model-len` must be >= 1, got {args.max_model_len}.")
    if args.max_schema_chars is not None and args.max_schema_chars < 1:
        raise ValueError(f"`--max-schema-chars` must be >= 1, got {args.max_schema_chars}.")
    if args.gpu_memory_utilization is not None and not (0.0 < args.gpu_memory_utilization <= 1.0):
        raise ValueError(
            "`--gpu-memory-utilization` must be in (0.0, 1.0], "
            f"got {args.gpu_memory_utilization}."
        )
    max_num_seqs = getattr(args, "max_num_seqs", None)
    if max_num_seqs is not None and max_num_seqs < 1:
        raise ValueError(f"`--max-num-seqs` must be >= 1, got {max_num_seqs}.")
    if args.backend == "hf":
        if args.max_model_len is not None:
            raise ValueError("`--max-model-len` is only supported with `--backend vllm`.")
        if args.prefix_caching is not None:
            raise ValueError("`--prefix-caching` is only supported with `--backend vllm`.")
        if args.language_model_only:
            raise ValueError("`--language-model-only` is only supported with `--backend vllm`.")
        if args.kv_cache_dtype is not None:
            raise ValueError("`--kv-cache-dtype` is only supported with `--backend vllm`.")
        if args.gpu_memory_utilization is not None:
            raise ValueError(
                "`--gpu-memory-utilization` is only supported with `--backend vllm`."
            )
        if max_num_seqs is not None:
            raise ValueError("`--max-num-seqs` is only supported with `--backend vllm`.")

    raw_dialect = args.dialect.strip().lower()
    if raw_dialect == "all":
        dialect_filter = "all"
    else:
        dialect_filter = normalize_dialect(raw_dialect)
        if dialect_filter not in SUPPORTED_DIALECTS:
            raise ValueError(
                f"Unsupported Spider 2.0-Lite dialect {args.dialect!r}; "
                f"choose all, {', '.join(SUPPORTED_DIALECTS)}."
            )

    spider2_root = _resolve_spider2_lite_root(args.spider2_dir)
    tasks = _load_spider2_lite_tasks(
        spider2_root,
        dialect_filter=dialect_filter,
        gold_only=args.gold_only,
    )
    if not tasks:
        raise ValueError(
            f"No Spider 2.0-Lite tasks found for dialect={dialect_filter!r}, "
            f"gold_only={args.gold_only}."
        )

    if args.sample_size is None:
        sampled = tasks
    else:
        sampled = _stratified_sample(tasks, sample_size=args.sample_size, seed=args.seed)

    model_id = _resolve_model(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = (
        _prepare_resume_state(
            output_path,
            expected_model=model_id,
            expected_dialect=dialect_filter,
        )
        if args.resume
        else set()
    )
    pending = [row for row in sampled if str(row["instance_id"]) not in completed_ids]
    completed_offset = len(sampled) - len(pending)

    if not pending:
        print(
            f"All {len(sampled)} rows already present in {output_path}; nothing to generate.",
            file=sys.stderr,
            flush=True,
        )
        return 0

    effective_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (DEFAULT_VLLM_CHUNK_SIZE if args.backend == "vllm" else 1)
    )
    if args.backend == "vllm" or effective_batch_size > 1:
        pending = sorted(
            pending,
            key=lambda item: (str(item["dialect"]), str(item["db_id"]), str(item["instance_id"])),
        )

    db_cache: dict[tuple[str, str], tuple[str, dict[str, list[str]], list[list[str]]]] = {}
    for row in pending:
        key = (str(row["dialect"]), str(row["db_id"]))
        if key not in db_cache:
            db_cache[key] = _load_db_resources(
                spider2_root,
                dialect=key[0],
                db_name=key[1],
                max_schema_chars=args.max_schema_chars,
            )

    raw_prompts = [
        _format_prompt(
            engine=SUPPORTED_DIALECTS[str(row["dialect"])],
            ddl=db_cache[(str(row["dialect"]), str(row["db_id"]))][0],
            question=str(row["question"]),
            external_knowledge_text=_load_external_knowledge(
                spider2_root, row.get("external_knowledge")
            ),
        )
        for row in pending
    ]

    enable_thinking = getattr(args, "enable_thinking", None)
    if args.backend == "vllm":
        batch_iter = _create_vllm_batch_iterator(
            pending=pending,
            raw_prompts=raw_prompts,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            chunk_size=effective_batch_size,
            dtype_name=args.dtype,
            max_model_len=args.max_model_len,
            prefix_caching=args.prefix_caching,
            seed=args.seed,
            enable_thinking=enable_thinking,
            trust_remote_code=args.trust_remote_code,
            language_model_only=args.language_model_only,
            kv_cache_dtype=args.kv_cache_dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
        )
    else:
        batch_iter = _create_hf_batch_iterator(
            pending=pending,
            raw_prompts=raw_prompts,
            model_id=model_id,
            max_new_tokens=args.max_new_tokens,
            batch_size=effective_batch_size,
            dtype_name=args.dtype,
            enable_thinking=enable_thinking,
            trust_remote_code=args.trust_remote_code,
        )

    sqlglot_ver = importlib.metadata.version("sqlglot")
    open_mode = "a" if args.resume and output_path.is_file() else "w"
    done_count = completed_offset
    total_count = len(sampled)

    with output_path.open(open_mode, encoding="utf-8", buffering=1) as out_fh:
        for batch_results, elapsed in batch_iter:
            last_db = ""
            last_iid = ""
            for row, raw_completion, truncated in batch_results:
                key = (str(row["dialect"]), str(row["db_id"]))
                last_db = key[1]
                last_iid = str(row["instance_id"])
                _, parsed_schema, parsed_fks = db_cache[key]
                record = _build_record(
                    row=row,
                    schema=parsed_schema,
                    foreign_keys=parsed_fks,
                    raw_completion=raw_completion,
                    truncated=truncated,
                    seed=args.seed,
                    model_id=model_id,
                    sqlglot_ver=sqlglot_ver,
                    enable_thinking=enable_thinking,
                )
                out_fh.write(json.dumps(record) + "\n")
                out_fh.flush()
                done_count += 1
            if len(batch_results) == 1:
                print(
                    f"[{done_count}/{total_count}] db={last_db} id={last_iid} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[{done_count}/{total_count}] batch={len(batch_results)} "
                    f"last={last_db}:{last_iid} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
    return 0


def _score_single_dialect(rows: Sequence[dict[str, Any]], dialect: str) -> dict[str, Any]:
    """Run all five `group-by-vibes` evaluators on a homogeneous-dialect Spider 2.0-Lite slice."""
    completions = [str(row["raw_completion"]) for row in rows]
    gold_sqls = [str(row.get("gold_sql") or "") for row in rows]
    schemas = [row.get("schema") for row in rows]
    foreign_keys = _coerce_row_foreign_keys(rows)
    has_gold = all(bool(g.strip()) for g in gold_sqls)

    valid_sql_res = compute_valid_sql_rate(
        completions,
        schemas,
        dialect=dialect,
        extractor=extract_fenced_or_last_sql,
        include_per_example=True,
    )
    wildcard_res = compute_wildcard_detector(
        completions,
        dialect=dialect,
        extractor=extract_fenced_or_last_sql,
        include_per_example=True,
    )

    result: dict[str, Any] = {
        "num_rows": len(rows),
        "dialect": dialect,
        "has_gold_sql": has_gold,
        "valid_sql_rate": valid_sql_res,
        "wildcard_detector": wildcard_res,
    }
    if has_gold:
        result["sql_bleu"] = compute_sql_bleu(
            completions,
            gold_sqls,
            dialect=dialect,
            extractor=extract_fenced_or_last_sql,
            include_per_example=True,
        )
        result["component_matching"] = compute_component_matching(
            completions,
            gold_sqls,
            schemas=schemas,
            foreign_keys=foreign_keys,
            dialect=dialect,
            extractor=extract_fenced_or_last_sql,
            include_per_example=True,
        )
        result["exact_matching"] = compute_exact_matching(
            completions,
            gold_sqls,
            schemas=schemas,
            foreign_keys=foreign_keys,
            dialect=dialect,
            extractor=extract_fenced_or_last_sql,
            include_per_example=True,
        )
    return result


def run_score(args: argparse.Namespace) -> int:
    """Score saved Spider 2.0-Lite JSONL completions strictly via core `group-by-vibes` APIs."""
    rows = _load_jsonl(Path(args.input))
    if not rows:
        raise ValueError(f"Input JSONL is empty: {args.input}")

    rows_by_dialect: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        raw_d = args.dialect or row.get("dialect")
        if raw_d:
            d = normalize_dialect(str(raw_d))
        else:
            d = infer_spider2_dialect(str(row["instance_id"]))
        rows_by_dialect[d].append(row)

    by_dialect: dict[str, dict[str, Any]] = {}
    for d in sorted(rows_by_dialect):
        by_dialect[d] = _score_single_dialect(rows_by_dialect[d], d)

    sqlglot_ver = importlib.metadata.version("sqlglot")
    dialects_present = sorted(by_dialect)
    metadata: dict[str, Any] = {
        "benchmark": "spider2-lite",
        "num_rows": len(rows),
        "dialects": dialects_present,
        "dialect": dialects_present[0] if len(dialects_present) == 1 else "multi",
        "extractor": "extract_fenced_or_last_sql",
        "truncated_count": sum(1 for row in rows if row.get("truncated")),
        "group_by_vibes_version": gbv_version,
        "sqlglot_version": sqlglot_ver,
    }

    summary: dict[str, Any] = {"metadata": metadata}
    if len(dialects_present) == 1:
        only = by_dialect[dialects_present[0]]
        for key in (
            "sql_bleu",
            "valid_sql_rate",
            "wildcard_detector",
            "component_matching",
            "exact_matching",
        ):
            if key in only:
                summary[key] = only[key]
    else:
        total_rows = len(rows)
        valid_count = sum(d["valid_sql_rate"]["valid_sql_count"] for d in by_dialect.values())
        syntax_count = sum(d["valid_sql_rate"]["syntax_valid_count"] for d in by_dialect.values())
        wild_count = sum(d["wildcard_detector"]["wildcard_count"] for d in by_dialect.values())
        wild_parsed = sum(d["wildcard_detector"]["parsed_count"] for d in by_dialect.values())
        overall: dict[str, Any] = {
            "num_rows": total_rows,
            "valid_sql_count": valid_count,
            "valid_sql_rate": valid_count / total_rows,
            "syntax_valid_count": syntax_count,
            "syntax_valid_rate": syntax_count / total_rows,
            "wildcard_count": wild_count,
            "wildcard_parsed_count": wild_parsed,
            "wildcard_rate": (wild_count / wild_parsed) if wild_parsed else None,
        }
        if all(d["has_gold_sql"] for d in by_dialect.values()):
            em_count = sum(d["exact_matching"]["exact_match_count"] for d in by_dialect.values())
            bleu_weighted = sum(
                (d["sql_bleu"]["bleu"] or 0.0) * d["sql_bleu"]["parsed_count"]
                for d in by_dialect.values()
            )
            bleu_parsed = sum(d["sql_bleu"]["parsed_count"] for d in by_dialect.values())
            overall["exact_match_count"] = em_count
            overall["exact_match"] = em_count / total_rows
            overall["sql_bleu_parsed_count"] = bleu_parsed
            overall["sql_bleu_weighted"] = (
                (bleu_weighted / bleu_parsed) if bleu_parsed else None
            )
        summary["overall"] = overall

    summary["by_dialect"] = by_dialect

    rendered = json.dumps(summary, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Spider 2.0-Lite multi-dialect benchmark runner for group-by-vibes."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser(
        "generate",
        help="Run Spider 2.0-Lite generation across BigQuery, Snowflake, and SQLite to JSONL.",
    )
    gen.add_argument("--output", required=True, help="Output JSONL path.")
    gen.add_argument(
        "--dialect",
        default="all",
        help="Target dialect: all (default), bigquery, snowflake, or sqlite.",
    )
    gen.add_argument(
        "--gold-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Restrict to the 256 tasks with public gold SQL in `xlang-ai/Spider2` "
            "(default: True; pass `--no-gold-only` for all 547 tasks)."
        ),
    )
    gen.add_argument(
        "--spider2-dir",
        default=None,
        help=(
            "Optional local checkout of `xlang-ai/Spider2` (or its `spider2-lite/` subdir). "
            f"Default: download & cache into `{DEFAULT_CACHE_DIR}`."
        ),
    )
    gen.add_argument(
        "--max-schema-chars",
        type=int,
        default=DEFAULT_MAX_SCHEMA_CHARS,
        help=(
            "Max characters of DDL included in each prompt (full schema dict is still stored "
            f"for offline grounding). Default: {DEFAULT_MAX_SCHEMA_CHARS}."
        ),
    )
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional dialect-stratified sample size (omit to run all selected tasks).",
    )
    gen.add_argument("--max-new-tokens", type=int, default=2048)
    gen.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Hugging Face model ID or preset ({', '.join(MODEL_PRESETS)}). "
            f"Default: {DEFAULT_MODEL}."
        ),
    )
    gen.add_argument(
        "--backend",
        choices=("hf", "vllm"),
        default="hf",
        help="Inference backend: 'hf' (Transformers) or 'vllm' (GPU/TPU). Default: hf.",
    )
    gen.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            f"Batch/chunk size (default: 1 for hf, {DEFAULT_VLLM_CHUNK_SIZE} for vllm). "
            "Batching > 1 groups prompts by (dialect, db_id, instance_id)."
        ),
    )
    gen.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "auto"),
        default="bfloat16",
        help="Model weight dtype ('bfloat16', 'float16', or 'auto'). Default: bfloat16.",
    )
    gen.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional context length limit passed to vLLM.",
    )
    gen.add_argument(
        "--prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable vLLM prefix caching (--backend vllm only).",
    )
    gen.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Explicitly set `enable_thinking` in `tokenizer.apply_chat_template` "
            "(e.g. `--no-enable-thinking` to disable reasoning mode)."
        ),
    )
    gen.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Forward `trust_remote_code=True` when loading model/tokenizer.",
    )
    gen.add_argument(
        "--language-model-only",
        action="store_true",
        default=False,
        help="Skip vision tower weights in vLLM (`--backend vllm` only).",
    )
    gen.add_argument(
        "--kv-cache-dtype",
        default=None,
        help="Optional vLLM KV cache dtype (e.g. 'fp8', 'nvfp4'; `--backend vllm` only).",
    )
    gen.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Optional vLLM GPU memory utilization fraction in (0, 1] (`--backend vllm` only).",
    )
    gen.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help=(
            "Optional vLLM max concurrent sequences "
            "(useful for hybrid Mamba/GDN models; `--backend vllm` only)."
        ),
    )
    gen.add_argument(
        "--resume",
        action="store_true",
        help="Skip instance_ids already present in --output and append remaining rows.",
    )

    score = subparsers.add_parser("score", help="Score JSONL records with core evaluators.")
    score.add_argument("--input", required=True, help="Input JSONL path.")
    score.add_argument("--output", default=None, help="Optional output JSON report path.")
    score.add_argument("--dialect", default=None, help="Override dialect stored in JSONL rows.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        return run_generate(args)
    if args.command == "score":
        return run_score(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

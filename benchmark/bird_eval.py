"""Isolated reference benchmark CLI for `birdsql/bird_mini_dev` evaluation.

Requires only core `group-by-vibes` for `score`; ML/HF packages (`examples` extra)
are imported lazily inside `generate`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import random
import sys
import time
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

DATASET_REPO = "birdsql/bird_mini_dev"
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_VLLM_CHUNK_SIZE = 64
MODEL_PRESETS: dict[str, str] = {
    "qwen-3b": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "finer-sql-3b": "griffith-bigdata/FINER-SQL-3B-v2",
}

DIALECT_FILES: dict[str, tuple[str, str, str]] = {
    "sqlite": (
        "SQLite",
        "data/mini_dev_sqlite.jsonl",
        "baseline_inference/schemas/sqlite.json",
    ),
    "postgres": (
        "PostgreSQL",
        "data/mini_dev_postgresql.jsonl",
        "baseline_inference/schemas/postgresql.json",
    ),
    "mysql": (
        "MySQL",
        "data/mini_dev_mysql.jsonl",
        "baseline_inference/schemas/mysql.json",
    ),
}
PROMPT_TEMPLATE_FILE = "baseline_inference/prompt_template.txt"


def _ddl_to_schema_dict(ddl: str, dialect: str) -> dict[str, list[str]]:
    """Parse `CREATE TABLE` DDL blocks into `{table: [columns]}` for `ValidSqlRate`."""
    schema: dict[str, list[str]] = {}
    for stmt in sqlglot.parse(ddl, read=dialect):
        if stmt is None:
            continue
        if isinstance(stmt, exp.Create) and isinstance(stmt.this, exp.Schema):
            tbl = stmt.this.this
            table_name = tbl.name if isinstance(tbl, exp.Table) else str(tbl)
            cols = [
                col.name
                for col in stmt.this.expressions
                if isinstance(col, exp.ColumnDef) and col.name
            ]
            if table_name:
                schema[table_name] = cols
    return schema


def _ddl_to_foreign_keys(ddl: str, dialect: str) -> list[list[str]]:
    """Extract deduplicated `[[child_table.col, parent_table.col], ...]` pairs from DDL."""
    norm_dialect = normalize_dialect(dialect)
    open_q, close_q = primary_identifier_delimiter(norm_dialect)
    special_chars = {".", open_q, close_q, '"', "`", "[", "]"}

    def format_ident(name: str) -> str:
        if any(ch.isspace() for ch in name) or any(ch in name for ch in special_chars):
            escaped = name.replace(close_q, close_q * 2)
            return f"{open_q}{escaped}{close_q}"
        return name

    def table_name(node: exp.Expr | None) -> str:
        if isinstance(node, exp.Table):
            return node.name
        return str(node) if node is not None else ""

    pairs: set[tuple[str, str]] = set()
    for stmt in sqlglot.parse(ddl, read=norm_dialect):
        if not isinstance(stmt, exp.Create) or not isinstance(stmt.this, exp.Schema):
            continue
        child_tbl = table_name(stmt.this.this)
        if not child_tbl:
            continue

        for fk in stmt.this.find_all(exp.ForeignKey):
            ref = fk.args.get("reference")
            if isinstance(ref, exp.Reference) and isinstance(ref.this, exp.Schema):
                parent_tbl = table_name(ref.this.this)
                child_cols = [
                    c.name for c in fk.expressions if isinstance(c, exp.Identifier) and c.name
                ]
                parent_cols = [
                    c.name for c in ref.this.expressions if isinstance(c, exp.Identifier) and c.name
                ]
                if parent_tbl and len(child_cols) == len(parent_cols) and len(child_cols) > 0:
                    for cc, pc in zip(child_cols, parent_cols, strict=True):
                        pairs.add(
                            (
                                f"{format_ident(child_tbl)}.{format_ident(cc)}",
                                f"{format_ident(parent_tbl)}.{format_ident(pc)}",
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
                    parent_tbl = table_name(kind.this.this)
                    parent_cols = [
                        c.name
                        for c in kind.this.expressions
                        if isinstance(c, exp.Identifier) and c.name
                    ]
                    if parent_tbl and len(parent_cols) == 1:
                        pairs.add(
                            (
                                f"{format_ident(child_tbl)}.{format_ident(col_def.name)}",
                                f"{format_ident(parent_tbl)}.{format_ident(parent_cols[0])}",
                            )
                        )

    return [[a, b] for a, b in sorted(pairs)]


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
    rows_by_diff: dict[str, list[dict[str, Any]]],
    sample_size: int,
) -> dict[str, int]:
    total = sum(len(items) for items in rows_by_diff.values())
    if sample_size <= 0 or sample_size > total:
        raise ValueError(f"`sample_size` must be between 1 and {total}, got {sample_size}.")

    raw_quotas = {k: (len(v) * sample_size) / total for k, v in rows_by_diff.items()}
    counts = {k: int(q) for k, q in raw_quotas.items()}
    remainder = sample_size - sum(counts.values())
    for k in sorted(raw_quotas, key=lambda name: raw_quotas[name] - counts[name], reverse=True):
        if remainder == 0:
            break
        if counts[k] < len(rows_by_diff[k]):
            counts[k] += 1
            remainder -= 1
    return counts


def _stratified_sample(
    questions: Sequence[dict[str, Any]],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in questions:
        diff = str(row.get("difficulty", "unknown"))
        by_diff[diff].append(row)

    counts = _proportional_counts(by_diff, sample_size)
    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for diff in sorted(by_diff):
        pool = sorted(by_diff[diff], key=lambda item: int(item["question_id"]))
        sampled.extend(rng.sample(pool, counts[diff]))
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
    template: str,
    *,
    engine: str,
    ddl: str,
    question: str,
    evidence: str,
) -> str:
    q_block = f"{question}\nExternal Knowledge: {evidence}" if evidence else question
    return template.format(engine=engine, schema=ddl, question_block=q_block)


def _resolve_model(model: str) -> str:
    """Resolve a preset alias to its Hugging Face repo ID, or return `model` unchanged."""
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
    """Apply chat template when available, otherwise return the raw prompt."""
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
    """Normalize `eos_token_id` on a tokenizer or generation config into integer IDs."""
    raw = getattr(obj, "eos_token_id", None)
    if raw is None or isinstance(raw, bool):
        return set()
    if isinstance(raw, int):
        return {raw}
    return {int(tok) for tok in raw}


def _resolve_pad_token_id(tokenizer: Any) -> int | None:
    """Return a single integer pad token ID, falling back to the first EOS token ID."""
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
    """Trim generated token IDs at the first EOS or trailing pads and report truncation."""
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
    """Split a sequence into contiguous chunks of length `size`."""
    if size < 1:
        raise ValueError(f"`batch_size` must be >= 1, got {size}.")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _prepare_resume_state(
    path: Path,
    *,
    expected_model: str,
    expected_dialect: str,
) -> set[int]:
    """Read completed question IDs from JSONL, validating metadata and repairing a partial tail."""
    if not path.is_file():
        return set()

    raw_lines = path.read_bytes().splitlines(keepends=True)
    completed: set[int] = set()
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
        if row_dialect is not None and normalize_dialect(str(row_dialect)) != expected_dialect:
            raise ValueError(
                f"Cannot resume {path}: existing dialect {row_dialect!r} != {expected_dialect!r}."
            )
        if "question_id" in obj:
            completed.add(int(obj["question_id"]))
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
    dialect: str,
    schema: dict[str, list[str]],
    foreign_keys: list[list[str]],
    raw_completion: str,
    truncated: bool,
    seed: int,
    model_id: str,
    sqlglot_ver: str,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Build a single benchmark JSONL output record."""
    record: dict[str, Any] = {
        "question_id": row["question_id"],
        "db_id": str(row["db_id"]),
        "difficulty": row.get("difficulty"),
        "dialect": dialect,
        "question": str(row["question"]),
        "evidence": str(row.get("evidence") or ""),
        "schema": schema,
        "foreign_keys": foreign_keys,
        "gold_sql": row["SQL"],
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
    """Load a causal LM using `dtype=`, falling back to `torch_dtype=` for older `transformers`."""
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
    """Initialize Hugging Face model/tokenizer and yield `(batch_results, elapsed)` per batch."""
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
    """Initialize vLLM engine and yield `(chunk_results, elapsed)` per checkpointed chunk."""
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
                    f"Prompt for question_id={row['question_id']} has {len(token_ids)} tokens, "
                    f"exceeding `--max-model-len {max_model_len}`."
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
                        f"vLLM returned no completions for question_id={row['question_id']}."
                    )
                first = out.outputs[0]
                results.append((row, str(first.text), first.finish_reason == "length"))
            yield results, elapsed

    return _iterate()


def run_generate(args: argparse.Namespace) -> int:
    """Download `bird_mini_dev`, optionally sample, run inference, and flush JSONL."""
    if args.max_new_tokens < 1:
        raise ValueError(f"`--max-new-tokens` must be >= 1, got {args.max_new_tokens}.")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError(f"`--batch-size` must be >= 1, got {args.batch_size}.")
    if args.max_model_len is not None and args.max_model_len < 1:
        raise ValueError(f"`--max-model-len` must be >= 1, got {args.max_model_len}.")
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

    dialect = normalize_dialect(args.dialect)
    if dialect not in DIALECT_FILES:
        raise ValueError(
            f"Unsupported BIRD dialect {args.dialect!r}; choose sqlite/postgres/mysql."
        )
    engine_label, data_file, schema_file = DIALECT_FILES[dialect]

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "`generate` requires the `examples` extras: `uv sync --extra examples`."
        ) from exc

    data_path = Path(hf_hub_download(repo_id=DATASET_REPO, filename=data_file, repo_type="dataset"))
    schema_path = Path(
        hf_hub_download(repo_id=DATASET_REPO, filename=schema_file, repo_type="dataset")
    )
    prompt_path = Path(
        hf_hub_download(repo_id=DATASET_REPO, filename=PROMPT_TEMPLATE_FILE, repo_type="dataset")
    )

    questions = _load_jsonl(data_path)
    if args.sample_size is None:
        sampled = sorted(questions, key=lambda item: int(item["question_id"]))
    else:
        sampled = _stratified_sample(questions, sample_size=args.sample_size, seed=args.seed)

    model_id = _resolve_model(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = (
        _prepare_resume_state(
            output_path,
            expected_model=model_id,
            expected_dialect=dialect,
        )
        if args.resume
        else set()
    )
    pending = [row for row in sampled if int(row["question_id"]) not in completed_ids]
    completed_offset = len(sampled) - len(pending)

    if not pending:
        print(
            f"All {len(sampled)} rows already present in {output_path}; nothing to generate.",
            file=sys.stderr,
            flush=True,
        )
        return 0

    raw_ddl_by_db: dict[str, str] = json.loads(schema_path.read_text(encoding="utf-8"))
    pending_dbs = {str(row["db_id"]) for row in pending}
    parsed_schemas_by_db = {
        db_id: _ddl_to_schema_dict(raw_ddl_by_db[db_id], dialect=dialect) for db_id in pending_dbs
    }
    parsed_fks_by_db = {
        db_id: _ddl_to_foreign_keys(raw_ddl_by_db[db_id], dialect=dialect) for db_id in pending_dbs
    }
    prompt_template = prompt_path.read_text(encoding="utf-8")

    effective_batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (DEFAULT_VLLM_CHUNK_SIZE if args.backend == "vllm" else 1)
    )
    if args.backend == "vllm" or effective_batch_size > 1:
        pending = sorted(pending, key=lambda item: (str(item["db_id"]), int(item["question_id"])))

    raw_prompts = [
        _format_prompt(
            prompt_template,
            engine=engine_label,
            ddl=raw_ddl_by_db[str(row["db_id"])],
            question=str(row["question"]),
            evidence=str(row.get("evidence") or ""),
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
            last_qid: Any = ""
            for row, raw_completion, truncated in batch_results:
                db_id = str(row["db_id"])
                last_db = db_id
                last_qid = row["question_id"]
                record = _build_record(
                    row=row,
                    dialect=dialect,
                    schema=parsed_schemas_by_db[db_id],
                    foreign_keys=parsed_fks_by_db[db_id],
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
                    f"[{done_count}/{total_count}] db={last_db} qid={last_qid} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[{done_count}/{total_count}] batch={len(batch_results)} "
                    f"last={last_db}:qid={last_qid} ({elapsed:.1f}s)",
                    file=sys.stderr,
                    flush=True,
                )
    return 0


def run_score(args: argparse.Namespace) -> int:
    """Score saved BIRD JSONL completions strictly via core `group-by-vibes` APIs."""
    rows = _load_jsonl(Path(args.input))
    if not rows:
        raise ValueError(f"Input JSONL is empty: {args.input}")

    dialect = normalize_dialect(args.dialect or str(rows[0].get("dialect") or "sqlite"))
    completions = [str(row["raw_completion"]) for row in rows]
    gold_sqls = [str(row["gold_sql"]) for row in rows]
    schemas = [row.get("schema") for row in rows]
    foreign_keys = _coerce_row_foreign_keys(rows)

    sql_bleu_res = compute_sql_bleu(
        completions,
        gold_sqls,
        dialect=dialect,
        extractor=extract_fenced_or_last_sql,
        include_per_example=True,
    )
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
    comp_match_res = compute_component_matching(
        completions,
        gold_sqls,
        schemas=schemas,
        foreign_keys=foreign_keys,
        dialect=dialect,
        extractor=extract_fenced_or_last_sql,
        include_per_example=True,
    )
    exact_match_res = compute_exact_matching(
        completions,
        gold_sqls,
        schemas=schemas,
        foreign_keys=foreign_keys,
        dialect=dialect,
        extractor=extract_fenced_or_last_sql,
        include_per_example=True,
    )

    by_diff: dict[str, dict[str, Any]] = {}
    diff_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        diff_groups[str(row.get("difficulty") or "unknown")].append(row)
    for diff, items in sorted(diff_groups.items()):
        d_preds = [str(r["raw_completion"]) for r in items]
        d_golds = [str(r["gold_sql"]) for r in items]
        d_schemas = [r.get("schema") for r in items]
        d_fks = _coerce_row_foreign_keys(items)
        d_bleu = compute_sql_bleu(
            d_preds, d_golds, dialect=dialect, extractor=extract_fenced_or_last_sql
        )
        d_valid = compute_valid_sql_rate(
            d_preds, d_schemas, dialect=dialect, extractor=extract_fenced_or_last_sql
        )
        d_wild = compute_wildcard_detector(
            d_preds, dialect=dialect, extractor=extract_fenced_or_last_sql
        )
        d_exact = compute_exact_matching(
            d_preds,
            d_golds,
            schemas=d_schemas,
            foreign_keys=d_fks,
            dialect=dialect,
            extractor=extract_fenced_or_last_sql,
        )
        by_diff[diff] = {
            "num_rows": len(items),
            "bleu": d_bleu["bleu"],
            "valid_sql_rate": d_valid["valid_sql_rate"],
            "syntax_valid_rate": d_valid["syntax_valid_rate"],
            "schema_grounded_rate": d_valid["schema_grounded_rate"],
            "wildcard_rate": d_wild["wildcard_rate"],
            "exact_match": d_exact["exact_match"],
            "exact_match_count": d_exact["exact_match_count"],
        }

    summary: dict[str, Any] = {
        "metadata": {
            "num_rows": len(rows),
            "dialect": dialect,
            "extractor": "extract_fenced_or_last_sql",
            "truncated_count": sum(1 for row in rows if row.get("truncated")),
            "group_by_vibes_version": gbv_version,
            "sqlglot_version": importlib.metadata.version("sqlglot"),
        },
        "sql_bleu": sql_bleu_res,
        "valid_sql_rate": valid_sql_res,
        "wildcard_detector": wildcard_res,
        "component_matching": comp_match_res,
        "exact_matching": exact_match_res,
        "by_difficulty": by_diff,
    }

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
        description="BIRD Mini-Dev benchmark runner for group-by-vibes."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser(
        "generate",
        help="Run full split or stratified sample generation to JSONL.",
    )
    gen.add_argument("--output", required=True, help="Output JSONL path.")
    gen.add_argument("--dialect", default="sqlite", help="sqlite, postgres, or mysql.")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional stratified sample size (omit to run the full split).",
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
            "Batching > 1 groups prompts by db_id and can introduce minor "
            "bfloat16 tie-breaking differences."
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
        help="Optional context length limit passed to vLLM (useful on 32 GB TPUs).",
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
        help="Skip question_ids already present in --output and append remaining rows.",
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

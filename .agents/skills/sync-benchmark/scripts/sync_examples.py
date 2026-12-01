"""Synchronize `benchmark/logs/` scores and `benchmark/README.md` with `group-by-vibes`."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import group_by_vibes
from group_by_vibes import compute_sql_bleu, extract_fenced_or_last_sql, normalize_dialect
from group_by_vibes.matching import COMPONENT_TYPES

BUILTIN_EVAL_KEYS = frozenset(
    {"sql_bleu", "valid_sql_rate", "wildcard_detector", "component_matching", "exact_matching"}
)
IGNORED_REPORT_SUBFIELDS = frozenset({"syntax_valid_rate", "schema_grounded_rate"})
FAILURE_KEY_ORDER = (
    "unknown_column",
    "syntax_error",
    "unknown_table",
    "multi_statement",
    "extraction_failed",
    "extraction_error",
    "empty_input",
    "command_fallback",
)
DIFFICULTY_ORDER = ("simple", "moderate", "challenging")
FORBIDDEN_README_SUBSTRINGS = (
    "Syntax Valid",
    "Schema Grounded",
    "syntax_valid_rate",
    "schema_grounded_rate",
    "/Users/",
    "artifacts/",
)
BANNED_PROMO_WORDS = (
    "seamless",
    "seamlessly",
    "robust",
    "blazingly",
    "effortlessly",
    "literally",
    "drastically",
    "obviously",
    "brilliant",
    "great",
    "smart",
    "correct",
    "correctly",
    "perfect",
    "excellent",
    "spot-on",
    "clean",
    "cleanly",
    "elegant",
    "comprehensive",
    "powerful",
)
BANNED_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in BANNED_PROMO_WORDS) + r")\b",
    re.IGNORECASE,
)
EXTRACTOR_VERSIONS_RE = re.compile(
    r"^\*\s+\*\*Extractor & Versions:\*\*\s+`([^`]+)`\s*,\s*"
    r"`group_by_vibes`\s+`([^`]+)`\s*,\s*`sqlglot`\s+`([^`]+)`",
    flags=re.MULTILINE,
)


@dataclass(frozen=True)
class ScoredRun:
    """Loaded JSONL completions and sibling `*_scores.json` report for one model run."""

    stem: str
    jsonl_path: Path
    score_path: Path
    model: str
    dialect: str
    num_rows: int
    rows: list[dict[str, Any]]
    scores: dict[str, Any]
    benchmark: str = "bird"


def _run_primary_bleu(run: ScoredRun) -> float | None:
    if "sql_bleu" in run.scores:
        val = run.scores["sql_bleu"].get("bleu")
        return float(val) if val is not None else None
    overall = run.scores.get("overall", {})
    val = overall.get("sql_bleu_weighted")
    return float(val) if val is not None else None


def _run_sort_key(run: ScoredRun) -> tuple[float, str, str]:
    bleu = _run_primary_bleu(run)
    bleu_val = bleu if bleu is not None else -1.0
    return (-bleu_val, run.model.lower(), run.stem)


def _check_headline_sql_bleu_order(readme_text: str) -> list[str]:
    """Verify every `### Headline Comparison` table orders models descending by SQL-BLEU."""
    errors: list[str] = []
    lines = readme_text.splitlines()
    for idx, line in enumerate(lines):
        if not line.strip().startswith("### Headline Comparison"):
            continue
        table_lines: list[str] = []
        for sub_line in lines[idx + 1 :]:
            stripped = sub_line.strip()
            if not table_lines:
                if not stripped:
                    continue
                if stripped.startswith("|"):
                    table_lines.append(stripped)
                    continue
                if stripped.startswith("#"):
                    break
            elif stripped.startswith("|"):
                table_lines.append(stripped)
            else:
                break
        if len(table_lines) < 3:
            errors.append("benchmark/README.md: incomplete table under `### Headline Comparison`.")
            continue
        headers = [cell.strip().strip("`") for cell in table_lines[0].strip("|").split("|")]
        model_cols = [
            (col_idx, hdr)
            for col_idx, hdr in enumerate(headers[1:], start=1)
            if not hdr.startswith("Delta (")
        ]
        bleu_row: list[str] | None = None
        for row_line in table_lines[2:]:
            cells = [cell.strip().strip("`") for cell in row_line.strip("|").split("|")]
            if cells and cells[0] == "**SQL-BLEU**":
                bleu_row = cells
                break
        if bleu_row is None:
            errors.append("benchmark/README.md: missing `**SQL-BLEU**` row in Headline Comparison.")
            continue
        pairs: list[tuple[str, float]] = []
        for col_idx, model_name in model_cols:
            if col_idx >= len(bleu_row):
                continue
            try:
                pairs.append((model_name, float(bleu_row[col_idx])))
            except ValueError:
                errors.append(
                    f"benchmark/README.md: non-numeric SQL-BLEU {bleu_row[col_idx]!r} "
                    f"for `{model_name}`."
                )
        for (m0, b0), (m1, b1) in zip(pairs, pairs[1:], strict=False):
            if b0 < b1:
                errors.append(
                    "benchmark/README.md: Headline Comparison models must be ordered descending "
                    f"by SQL-BLEU (`{m0}`={b0:.4f} precedes `{m1}`={b1:.4f})."
                )
    return errors


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "benchmark" / "bird_eval.py"
        ).is_file():
            return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "pyproject.toml").is_file():
        return cwd
    raise RuntimeError("Could not locate repository root containing `benchmark/bird_eval.py`.")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _expected_evaluators() -> list[str]:
    exported = getattr(group_by_vibes, "__all__", [])
    return sorted(name.removeprefix("compute_") for name in exported if name.startswith("compute_"))


def _detect_benchmark(jsonl_path: Path, rows: Sequence[dict[str, Any]]) -> str:
    """Identify whether a benchmark log belongs to `spider2-lite` or `bird`."""
    if jsonl_path.stem.startswith("spider2_lite"):
        return "spider2-lite"
    if rows and "instance_id" in rows[0]:
        return "spider2-lite"
    return "bird"


def _run_benchmark_score(
    root: Path,
    benchmark: str,
    input_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    script_name = "spider2_lite_eval.py" if benchmark == "spider2-lite" else "bird_eval.py"
    cmd = [
        sys.executable,
        str(root / "benchmark" / script_name),
        "score",
        "--input",
        str(input_path),
    ]
    if output_path is not None:
        cmd.extend(["--output", str(output_path)])
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True)
    if output_path is not None:
        return json.loads(output_path.read_text(encoding="utf-8"))
    return json.loads(proc.stdout)


def _run_bird_score(
    root: Path, input_path: Path, output_path: Path | None = None
) -> dict[str, Any]:
    return _run_benchmark_score(root, "bird", input_path, output_path)


def _score_eval_keys(payload: dict[str, Any]) -> set[str]:
    top_keys = set(payload.keys()) - {"metadata", "by_difficulty", "by_dialect", "overall"}
    if top_keys:
        return top_keys
    by_dialect = payload.get("by_dialect")
    if isinstance(by_dialect, dict) and by_dialect:
        per_dialect_sets = [
            set(entry.keys()) - {"num_rows", "dialect", "has_gold_sql"}
            for entry in by_dialect.values()
            if isinstance(entry, dict)
        ]
        if per_dialect_sets:
            return set.intersection(*per_dialect_sets)
    return set()


def _inspect_log_file(
    root: Path,
    jsonl_path: Path,
    expected_evals: Sequence[str],
    gbv_ver: str,
    sqlglot_ver: str,
) -> dict[str, Any]:
    rows = _load_jsonl(jsonl_path)
    benchmark = _detect_benchmark(jsonl_path, rows)
    models = sorted({str(r.get("model", "")) for r in rows if r.get("model")})
    dialects = sorted({normalize_dialect(str(r.get("dialect") or "sqlite")) for r in rows})
    score_path = jsonl_path.with_name(f"{jsonl_path.stem}_scores.json")
    is_probe = jsonl_path.stem.endswith("_probe")

    score_exists = score_path.is_file()
    score_gbv_ver: str | None = None
    score_sg_ver: str | None = None
    score_rows: int | None = None
    missing_evals: list[str] = list(expected_evals)
    stale_reason: list[str] = []

    if score_exists:
        payload = json.loads(score_path.read_text(encoding="utf-8"))
        meta = payload.get("metadata", {})
        score_gbv_ver = meta.get("group_by_vibes_version")
        score_sg_ver = meta.get("sqlglot_version")
        score_rows = meta.get("num_rows")
        present = _score_eval_keys(payload)
        missing_evals = sorted(set(expected_evals) - present)
        if score_gbv_ver != gbv_ver:
            stale_reason.append(f"gbv_version {score_gbv_ver!r} != {gbv_ver!r}")
        if score_sg_ver != sqlglot_ver:
            stale_reason.append(f"sqlglot_version {score_sg_ver!r} != {sqlglot_ver!r}")
        if score_rows != len(rows):
            stale_reason.append(f"num_rows {score_rows} != {len(rows)}")
        if jsonl_path.stat().st_mtime > score_path.stat().st_mtime:
            stale_reason.append("jsonl newer than score json")
        if missing_evals:
            stale_reason.append(f"missing evaluators: {missing_evals}")
    else:
        stale_reason.append("missing score json")

    return {
        "path": str(jsonl_path.relative_to(root)),
        "stem": jsonl_path.stem,
        "benchmark": benchmark,
        "is_probe": is_probe,
        "num_rows": len(rows),
        "models": models,
        "dialects": dialects,
        "score_path": str(score_path.relative_to(root)),
        "score_exists": score_exists,
        "score_gbv_version": score_gbv_ver,
        "score_sqlglot_version": score_sg_ver,
        "missing_evaluators": missing_evals,
        "stale": bool(stale_reason),
        "stale_reasons": stale_reason,
    }


def cmd_audit(root: Path) -> int:
    """Audit exported evaluators against `bird_eval.py`, `spider2_lite_eval.py`, and logs."""
    gbv_ver = group_by_vibes.__version__
    sqlglot_ver = importlib.metadata.version("sqlglot")
    expected = _expected_evaluators()

    sample_path = root / "benchmark" / "fixtures" / "bird_sample.jsonl"
    sample_payload = _run_bird_score(root, sample_path)
    bird_eval_keys = sorted(_score_eval_keys(sample_payload))
    unwired = sorted(set(expected) - set(bird_eval_keys))

    spider2_eval_keys: list[str] = []
    unwired_spider2: list[str] = []
    if (root / "benchmark" / "spider2_lite_eval.py").is_file():
        with tempfile.TemporaryDirectory() as tmpdir:
            smoke_path = Path(tmpdir) / "spider2_lite_smoke.jsonl"
            smoke_row = {
                "question_id": 0,
                "instance_id": "local001",
                "db_id": "demo",
                "dialect": "sqlite",
                "question": "List user IDs.",
                "schema": {"users": ["id"]},
                "foreign_keys": [],
                "gold_sql": "SELECT id FROM users",
                "raw_completion": "```sql\nSELECT id FROM users\n```",
                "truncated": False,
                "model": "smoke/model",
            }
            smoke_path.write_text(json.dumps(smoke_row) + "\n", encoding="utf-8")
            s2_payload = _run_benchmark_score(root, "spider2-lite", smoke_path)
            spider2_eval_keys = sorted(_score_eval_keys(s2_payload))
            unwired_spider2 = sorted(set(expected) - set(spider2_eval_keys))

    logs_dir = root / "benchmark" / "logs"
    jsonl_files = sorted(logs_dir.glob("*.jsonl")) if logs_dir.is_dir() else []
    log_reports = [
        _inspect_log_file(root, path, expected, gbv_ver, sqlglot_ver) for path in jsonl_files
    ]

    report = {
        "group_by_vibes_version": gbv_ver,
        "sqlglot_version": sqlglot_ver,
        "exported_evaluators": expected,
        "bird_eval_evaluators": bird_eval_keys,
        "unwired_evaluators": unwired,
        "spider2_lite_eval_evaluators": spider2_eval_keys,
        "unwired_spider2_lite_evaluators": unwired_spider2,
        "logs": log_reports,
    }
    print(json.dumps(report, indent=2))
    return 1 if (unwired or unwired_spider2) else 0


def _short_labels(models: Sequence[str]) -> tuple[list[str], list[str]]:
    raw_short: list[str] = []
    raw_delta: list[str] = []
    for model in models:
        low = model.lower()
        if "xiyansql" in low:
            raw_short.append("XiYanSQL")
            raw_delta.append("XiYan")
        elif "finer-sql" in low or "finersql" in low:
            raw_short.append("FINER-SQL")
            raw_delta.append("FINER-SQL")
        elif "qwen" in low:
            raw_short.append("Qwen")
            raw_delta.append("Qwen")
        else:
            tail = model.split("/")[-1]
            raw_short.append(tail)
            raw_delta.append(tail)

    if len(set(raw_short)) < len(raw_short):
        raw_short = [m.split("/")[-1] for m in models]
        raw_delta = list(raw_short)
    return raw_short, raw_delta


def _fmt_delta_float(val: float, digits: int = 4) -> str:
    if abs(val) < 0.5 * (10.0 ** (-digits)):
        return f"`{0.0:.{digits}f}`"
    return f"`{val:+.{digits}f}`"


def _fmt_delta_pp(val: float, digits: int = 1) -> str:
    pp = val * 100.0
    if abs(pp) < 0.5 * (10.0 ** (-digits)):
        return f"`{0.0:.{digits}f} pp`"
    return f"`{pp:+.{digits}f} pp`"


def _fmt_delta_int(val: int) -> str:
    if val == 0:
        return "`0`"
    return f"`{val:+d}`"


def _dialect_display(dialect: str) -> str:
    return {
        "sqlite": "SQLite",
        "postgres": "PostgreSQL",
        "mysql": "MySQL",
        "bigquery": "BigQuery",
        "snowflake": "Snowflake",
        "multi": "BigQuery / Snowflake / SQLite",
    }.get(dialect, dialect.upper())


def _bleu_stats(per_example: Sequence[float | None]) -> dict[str, Any]:
    vals = sorted(float(v) for v in per_example if v is not None)
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p75": 0.0,
            "max": 0.0,
            "exact": 0,
        }
    return {
        "n": n,
        "min": vals[0],
        "p25": vals[n // 4],
        "median": vals[n // 2],
        "mean": sum(vals) / n,
        "p75": vals[(3 * n) // 4],
        "max": vals[-1],
        "exact": sum(1 for x in vals if x >= 1.0 - 1e-9),
    }


def _md_table(
    headers: Sequence[str], alignments: Sequence[str], rows: Sequence[Sequence[str]]
) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _extract_patterns(sql_list: Sequence[str]) -> dict[str, float | int]:
    n = len(sql_list)
    if n == 0:
        return {"t1": 0, "inner": 0, "with": 0, "cast": 0, "cond": 0, "avg_chars": 0.0}
    return {
        "t1": sum(" T1" in s or " AS T1" in s for s in sql_list),
        "inner": sum("INNER JOIN" in s.upper() for s in sql_list),
        "with": sum(s.lstrip().upper().startswith("WITH ") for s in sql_list),
        "cast": sum("CAST(" in s.upper() for s in sql_list),
        "cond": sum(("CASE " in s.upper() or "IIF(" in s.upper()) for s in sql_list),
        "avg_chars": sum(len(s) for s in sql_list) / n,
    }


def _render_headline_section(runs: Sequence[ScoredRun], delta_tag: str | None) -> list[str]:
    is_pair = len(runs) == 2 and delta_tag is not None
    headers = ["Metric"] + [f"`{r.model}`" for r in runs]
    aligns = ["---"] + ["---:"] * len(runs)
    if is_pair:
        headers.append(f"Delta ({delta_tag})")
        aligns.append("---:")

    rows: list[list[str]] = []
    sb_list = [r.scores["sql_bleu"] for r in runs]
    vs_list = [r.scores["valid_sql_rate"] for r in runs]
    wd_list = [r.scores["wildcard_detector"] for r in runs]
    meta_list = [r.scores["metadata"] for r in runs]
    bstats = [_bleu_stats(sb["per_example_bleu"]) for sb in sb_list]

    def add_row(label: str, vals: list[str], delta: str | None = None) -> None:
        if is_pair:
            rows.append([label, *vals, delta or ""])
        else:
            rows.append([label, *vals])

    add_row(
        "**SQL-BLEU**",
        [f"`{sb['bleu']:.4f}`" for sb in sb_list],
        _fmt_delta_float(sb_list[1]["bleu"] - sb_list[0]["bleu"], 4) if is_pair else None,
    )
    add_row(
        "**Parsed Queries (SQL-BLEU)**",
        [
            f"`{sb['parsed_count']}/{sb['num_examples']}` (`{sb['parse_success_rate']:.1%}`)"
            for sb in sb_list
        ],
        (
            f"{_fmt_delta_pp(sb_list[1]['parse_success_rate'] - sb_list[0]['parse_success_rate'])} "
            f"({_fmt_delta_int(sb_list[1]['parsed_count'] - sb_list[0]['parsed_count'])})"
        )
        if is_pair
        else None,
    )
    add_row(
        "**SQL-BLEU precisions (1 / 2 / 3 / 4)**",
        ["`" + " / ".join(f"{p:.3f}" for p in sb["precisions"]) + "`" for sb in sb_list],
        (
            "`"
            + " / ".join(
                f"{p1 - p0:+.3f}"
                for p0, p1 in zip(sb_list[0]["precisions"], sb_list[1]["precisions"], strict=True)
            )
            + "`"
        )
        if is_pair
        else None,
    )
    add_row(
        "**AST Token Length (Pred / Gold)**",
        [f"`{sb['translation_length']:,} / {sb['reference_length']:,}`" for sb in sb_list],
        f"`{sb_list[1]['translation_length'] - sb_list[0]['translation_length']:+,}` pred tokens"
        if is_pair
        else None,
    )
    add_row(
        "**Length Ratio / Brevity Penalty**",
        [f"`{sb['length_ratio']:.3f}` / `{sb['brevity_penalty']:.3f}`" for sb in sb_list],
        (
            f"{_fmt_delta_float(sb_list[1]['length_ratio'] - sb_list[0]['length_ratio'], 3)} / "
            f"{_fmt_delta_float(sb_list[1]['brevity_penalty'] - sb_list[0]['brevity_penalty'], 3)}"
        )
        if is_pair
        else None,
    )
    add_row(
        "**Per-example SQL-BLEU (min / p25 / median / mean / p75 / max)**",
        [
            "`"
            + " / ".join(f"{st[k]:.4f}" for k in ("min", "p25", "median", "mean", "p75", "max"))
            + "`"
            for st in bstats
        ],
        (
            f"median {_fmt_delta_float(bstats[1]['median'] - bstats[0]['median'], 4)}, "
            f"mean {_fmt_delta_float(bstats[1]['mean'] - bstats[0]['mean'], 4)}"
        )
        if is_pair
        else None,
    )
    add_row(
        "**Exact Canonical Matches (`BLEU = 1.0`)**",
        [f"`{st['exact']}`" for st in bstats],
        _fmt_delta_int(bstats[1]["exact"] - bstats[0]["exact"]) if is_pair else None,
    )
    if all("exact_matching" in r.scores for r in runs):
        em_list = [r.scores["exact_matching"] for r in runs]
        em_vals = [
            (
                f"`{em['exact_match']:.1%}` (`{em['exact_match_count']}/{em['scored_count']}`)"
                if em.get("exact_match") is not None
                else "`N/A` (`0/0`)"
            )
            for em in em_list
        ]
        em_delta: str | None = None
        if (
            is_pair
            and em_list[0].get("exact_match") is not None
            and em_list[1].get("exact_match") is not None
        ):
            cnt_delta = em_list[1]["exact_match_count"] - em_list[0]["exact_match_count"]
            em_delta = (
                f"{_fmt_delta_pp(em_list[1]['exact_match'] - em_list[0]['exact_match'])} "
                f"({_fmt_delta_int(cnt_delta)})"
            )
        add_row("**Exact Match Accuracy**", em_vals, em_delta)
    add_row(
        "**Valid SQL Rate**",
        [
            f"`{vs['valid_sql_rate']:.1%}` (`{vs['valid_sql_count']}/{vs['num_examples']}`)"
            for vs in vs_list
        ],
        (
            f"{_fmt_delta_pp(vs_list[1]['valid_sql_rate'] - vs_list[0]['valid_sql_rate'])} "
            f"({_fmt_delta_int(vs_list[1]['valid_sql_count'] - vs_list[0]['valid_sql_count'])})"
        )
        if is_pair
        else None,
    )
    add_row(
        "**Wildcard Rate (`SELECT *`)**",
        [
            f"`{wd['wildcard_rate']:.1%}` (`{wd['wildcard_count']}/{wd['parsed_count']}`)"
            for wd in wd_list
        ],
        _fmt_delta_pp(wd_list[1]["wildcard_rate"] - wd_list[0]["wildcard_rate"])
        if is_pair
        else None,
    )

    extra_keys = sorted(set(_score_eval_keys(runs[0].scores)) - BUILTIN_EVAL_KEYS)
    for eval_key in extra_keys:
        dicts = [r.scores.get(eval_key, {}) for r in runs]
        scalar_fields = [
            k
            for k, v in dicts[0].items()
            if k not in IGNORED_REPORT_SUBFIELDS
            and not k.startswith("per_example")
            and k not in {"num_examples", "dialect"}
            and isinstance(v, (int, float, bool, str))
        ]
        for field in scalar_fields:
            vals = [d.get(field) for d in dicts]
            rendered = [f"`{v:.4f}`" if isinstance(v, float) else f"`{v}`" for v in vals]
            delta_str: str | None = None
            if is_pair and isinstance(vals[0], (int, float)) and isinstance(vals[1], (int, float)):
                if isinstance(vals[0], float) or isinstance(vals[1], float):
                    delta_str = _fmt_delta_float(float(vals[1]) - float(vals[0]), 4)
                else:
                    delta_str = _fmt_delta_int(int(vals[1]) - int(vals[0]))
            add_row(f"**{eval_key}.{field}**", rendered, delta_str)

    add_row(
        "**Truncated Completions**",
        [f"`{m['truncated_count']}`" for m in meta_list],
        _fmt_delta_int(int(meta_list[1]["truncated_count"]) - int(meta_list[0]["truncated_count"]))
        if is_pair
        else None,
    )

    title = "### Headline Comparison" if len(runs) >= 2 else "### Headline Metrics"
    return [title, "", *_md_table(headers, aligns, rows)]


def _render_component_matching_section(
    runs: Sequence[ScoredRun], delta_tag: str | None
) -> list[str]:
    if not all("component_matching" in r.scores for r in runs):
        return []
    is_pair = len(runs) == 2 and delta_tag is not None
    headers = ["Component"] + [f"`{r.model}`" for r in runs]
    aligns = ["---"] + ["---:"] * len(runs)
    if is_pair:
        headers.append(f"Delta ({delta_tag})")
        aligns.append("---:")

    rows: list[list[str]] = []
    for comp in COMPONENT_TYPES:
        f1_vals = [
            r.scores["component_matching"].get("components", {}).get(comp, {}).get("f1")
            for r in runs
        ]
        if all(val is None for val in f1_vals):
            continue
        cells = [f"`{float(val):.3f}`" if val is not None else "`N/A`" for val in f1_vals]
        if is_pair:
            if f1_vals[0] is not None and f1_vals[1] is not None:
                cells.append(_fmt_delta_float(float(f1_vals[1]) - float(f1_vals[0]), 3))
            else:
                cells.append("")
        rows.append([f"`{comp}`", *cells])

    return ["### Component Matching F1", "", *_md_table(headers, aligns, rows)]


def _render_difficulty_section(runs: Sequence[ScoredRun], short_labels: Sequence[str]) -> list[str]:
    is_pair = len(runs) == 2
    diff_keys_all = {k for r in runs for k in r.scores.get("by_difficulty", {})}
    ordered_diffs = [d for d in DIFFICULTY_ORDER if d in diff_keys_all] + sorted(
        diff_keys_all - set(DIFFICULTY_ORDER)
    )
    has_exact = bool(ordered_diffs) and all(
        "exact_match" in r.scores["by_difficulty"][d] for r in runs for d in ordered_diffs
    )

    headers = ["Difficulty", "Rows"]
    aligns = ["---", "---:"]
    for label in short_labels:
        headers.append(f"{label} SQL-BLEU")
        aligns.append("---:")
    if is_pair:
        headers.append("Delta BLEU")
        aligns.append("---:")
    for label in short_labels:
        headers.append(f"{label} Valid SQL")
        aligns.append("---:")
    if is_pair:
        headers.append("Delta Valid SQL")
        aligns.append("---:")
    if has_exact:
        for label in short_labels:
            headers.append(f"{label} Exact Match")
            aligns.append("---:")
        if is_pair:
            headers.append("Delta Exact Match")
            aligns.append("---:")

    table_rows: list[list[str]] = []
    for diff in ordered_diffs:
        slices = [r.scores["by_difficulty"][diff] for r in runs]
        num_rows = slices[0]["num_rows"]
        valid_counts = [
            sum(
                1
                for i, item in enumerate(r.rows)
                if str(item.get("difficulty") or "unknown") == diff
                and r.scores["valid_sql_rate"]["per_example"][i]["syntax_valid"]
                and r.scores["valid_sql_rate"]["per_example"][i]["schema_valid"] is not False
            )
            for r in runs
        ]
        row: list[str] = [f"`{diff}`", str(num_rows)]
        row.extend(f"`{s['bleu']:.4f}`" for s in slices)
        if is_pair:
            row.append(_fmt_delta_float(slices[1]["bleu"] - slices[0]["bleu"], 4))
        row.extend(
            f"`{s['valid_sql_rate']:.1%}` (`{cnt}`)"
            for s, cnt in zip(slices, valid_counts, strict=True)
        )
        if is_pair:
            row.append(_fmt_delta_pp(slices[1]["valid_sql_rate"] - slices[0]["valid_sql_rate"]))
        if has_exact:
            for s in slices:
                em_val = s.get("exact_match")
                em_cnt = int(s.get("exact_match_count", 0))
                row.append(f"`{em_val:.1%}` (`{em_cnt}`)" if em_val is not None else "`N/A` (`0`)")
            if is_pair:
                e0 = slices[0].get("exact_match")
                e1 = slices[1].get("exact_match")
                row.append(
                    _fmt_delta_pp(float(e1) - float(e0))
                    if e0 is not None and e1 is not None
                    else ""
                )
        table_rows.append(row)

    return ["### Breakdown by Difficulty", "", *_md_table(headers, aligns, table_rows)]


def _render_database_section(
    runs: Sequence[ScoredRun], short_labels: Sequence[str], dialect: str
) -> list[str]:
    is_pair = len(runs) == 2
    by_db: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(runs[0].rows):
        by_db[str(item["db_id"])].append(idx)

    headers = ["Database", "Rows"]
    aligns = ["---", "---:"]
    for label in short_labels:
        headers.append(f"{label} SQL-BLEU")
        aligns.append("---:")
    if is_pair:
        headers.append("Delta BLEU")
        aligns.append("---:")
    for label in short_labels:
        headers.append(f"{label} Valid SQL")
        aligns.append("---:")
    if is_pair:
        headers.append("Delta Valid SQL")
        aligns.append("---:")

    table_rows: list[list[str]] = []
    for db in sorted(by_db):
        idxs = by_db[db]
        n = len(idxs)
        bleus: list[float] = []
        valid_counts: list[int] = []
        valid_rates: list[float] = []

        for r in runs:
            row_map = {item["question_id"]: i for i, item in enumerate(r.rows)}
            mapped_idxs = [row_map[runs[0].rows[i]["question_id"]] for i in idxs]
            preds = [str(r.rows[i]["raw_completion"]) for i in mapped_idxs]
            refs = [[str(r.rows[i]["gold_sql"])] for i in mapped_idxs]
            b_res = compute_sql_bleu(
                preds, refs, dialect=dialect, extractor=extract_fenced_or_last_sql
            )
            bleus.append(float(b_res["bleu"]) if b_res["bleu"] is not None else 0.0)
            v_cnt = sum(
                1
                for i in mapped_idxs
                if r.scores["valid_sql_rate"]["per_example"][i]["syntax_valid"]
                and r.scores["valid_sql_rate"]["per_example"][i]["schema_valid"] is not False
            )
            valid_counts.append(v_cnt)
            valid_rates.append(v_cnt / n)

        row: list[str] = [f"`{db}`", str(n)]
        row.extend(f"`{b:.4f}`" for b in bleus)
        if is_pair:
            row.append(_fmt_delta_float(bleus[1] - bleus[0], 4))
        row.extend(
            f"`{vr:.1%}` (`{cnt}`)" for vr, cnt in zip(valid_rates, valid_counts, strict=True)
        )
        if is_pair:
            row.append(_fmt_delta_pp(valid_rates[1] - valid_rates[0]))
        table_rows.append(row)

    return ["### Breakdown by Database", "", *_md_table(headers, aligns, table_rows)]


def _render_paired_section(runs: Sequence[ScoredRun], short_labels: Sequence[str]) -> list[str]:
    if len(runs) != 2:
        return []
    r0, r1 = runs[0], runs[1]
    l0, l1 = short_labels[0], short_labels[1]
    qids0 = {item["question_id"]: i for i, item in enumerate(r0.rows)}
    qids1 = {item["question_id"]: i for i, item in enumerate(r1.rows)}
    if set(qids0) != set(qids1):
        return []

    n = len(qids0)
    both_ok = r1_only = r0_only = neither = 0
    r0_wins = r1_wins = ties = 0
    joint_b0: list[float] = []
    joint_b1: list[float] = []

    for qid in sorted(qids0):
        i0, i1 = qids0[qid], qids1[qid]
        v0 = r0.scores["valid_sql_rate"]["per_example"][i0]
        v1 = r1.scores["valid_sql_rate"]["per_example"][i1]
        ok0 = bool(v0["syntax_valid"] and v0["schema_valid"] is not False)
        ok1 = bool(v1["syntax_valid"] and v1["schema_valid"] is not False)
        if ok0 and ok1:
            both_ok += 1
        elif ok1:
            r1_only += 1
        elif ok0:
            r0_only += 1
        else:
            neither += 1

        b0 = r0.scores["sql_bleu"]["per_example_bleu"][i0]
        b1 = r1.scores["sql_bleu"]["per_example_bleu"][i1]
        if b0 is not None and b1 is not None:
            joint_b0.append(float(b0))
            joint_b1.append(float(b1))
        sb0 = -1.0 if b0 is None else float(b0)
        sb1 = -1.0 if b1 is None else float(b1)
        if abs(sb1 - sb0) < 1e-9:
            ties += 1
        elif sb0 > sb1:
            r0_wins += 1
        else:
            r1_wins += 1

    valid_rows = [
        ["Both models valid", f"`{both_ok}`", f"`{both_ok / n:.1%}`"],
        [f"{l1} valid only", f"`{r1_only}`", f"`{r1_only / n:.1%}`"],
        [f"{l0} valid only", f"`{r0_only}`", f"`{r0_only / n:.1%}`"],
        ["Neither model valid", f"`{neither}`", f"`{neither / n:.1%}`"],
    ]
    bleu_rows = [
        [f"{l0} higher BLEU", f"`{r0_wins}`", f"`{r0_wins / n:.1%}`"],
        [f"{l1} higher BLEU", f"`{r1_wins}`", f"`{r1_wins / n:.1%}`"],
        ["Tied", f"`{ties}`", f"`{ties / n:.1%}`"],
    ]

    mean_note = ""
    if joint_b0:
        m0 = sum(joint_b0) / len(joint_b0)
        m1 = sum(joint_b1) / len(joint_b1)
        mean_note = (
            f"Unparseable predictions rank below parsed predictions; across the `{len(joint_b0)}` "
            f"jointly parsed queries, mean per-example `SQL-BLEU` is `{m0:.4f}` for {l0} vs. "
            f"`{m1:.4f}` for {l1} ({_fmt_delta_float(m1 - m0, 4)})."
        )

    lines = [
        f"### Paired Head-to-Head Outcomes (Same {n} Questions)",
        "",
        "#### Valid SQL Rate Agreement",
        "",
        *_md_table(["Outcome Category", "Count", "Share"], ["---", "---:", "---:"], valid_rows),
        "",
        f"#### Per-Example SQL-BLEU Head-to-Head (`n = {n}`)",
        "",
    ]
    if mean_note:
        lines.extend([mean_note, ""])
    lines.extend(
        _md_table(["Outcome Category", "Count", "Share"], ["---", "---:", "---:"], bleu_rows)
    )
    return lines


def _render_failure_section(runs: Sequence[ScoredRun], delta_tag: str | None) -> list[str]:
    is_pair = len(runs) == 2 and delta_tag is not None
    all_keys = {k for r in runs for k in r.scores["valid_sql_rate"]["failure_counts"]}
    ordered = [k for k in FAILURE_KEY_ORDER if k in all_keys] + sorted(
        all_keys - set(FAILURE_KEY_ORDER)
    )

    headers = ["Failure Reason"] + [f"`{r.model}`" for r in runs]
    aligns = ["---"] + ["---:"] * len(runs)
    if is_pair:
        headers.append(f"Delta ({delta_tag})")
        aligns.append("---:")

    table_rows: list[list[str]] = []
    for key in ordered:
        counts = [int(r.scores["valid_sql_rate"]["failure_counts"].get(key, 0)) for r in runs]
        row = [f"`{key}`", *(f"`{c}`" for c in counts)]
        if is_pair:
            row.append(_fmt_delta_int(counts[1] - counts[0]))
        table_rows.append(row)

    return [
        "### Failure Breakdown (`valid_sql_rate.failure_counts`)",
        "",
        *_md_table(headers, aligns, table_rows),
    ]


def _render_style_section(runs: Sequence[ScoredRun]) -> list[str]:
    n = runs[0].num_rows
    gold_stats = _extract_patterns([str(item["gold_sql"]) for item in runs[0].rows])
    model_stats = [
        _extract_patterns(
            [extract_fenced_or_last_sql(str(item["raw_completion"])) or "" for item in r.rows]
        )
        for r in runs
    ]
    headers = ["Pattern", "Gold SQL"] + [f"`{r.model}`" for r in runs]
    aligns = ["---", "---:"] + ["---:"] * len(runs)
    specs = (
        ("`T1`/`T2` table aliases", "t1", False),
        ("Explicit `INNER JOIN`", "inner", False),
        ("`WITH` CTEs", "with", False),
        ("`CAST(...)` expressions", "cast", False),
        ("`CASE` / `IIF` conditionals", "cond", False),
        ("Mean extracted query length (chars)", "avg_chars", True),
    )

    table_rows: list[list[str]] = []
    for label, key, is_float in specs:
        all_stats = [gold_stats, *model_stats]
        if is_float:
            vals = [f"`{float(st[key]):.1f}`" for st in all_stats]
        else:
            vals = [f"`{int(st[key])}` (`{int(st[key]) / n:.1%}`)" for st in all_stats]
        table_rows.append([label, *vals])

    return [
        f"### SQL Style & Structural Patterns (`n = {n}`)",
        "",
        *_md_table(headers, aligns, table_rows),
    ]


def _render_cohort_report(dialect: str, num_rows: int, runs: Sequence[ScoredRun]) -> list[str]:
    dialect_label = _dialect_display(dialect)
    split_desc = "Full Split" if num_rows == 500 else "Stratified Sample"
    heading = (
        f"## Comparative Evaluation Report ({dialect_label}, {split_desc}, n={num_rows})"
        if len(runs) >= 2
        else f"## Evaluation Report ({dialect_label}, {split_desc}, n={num_rows})"
    )

    short_labels, delta_labels = _short_labels([r.model for r in runs])
    delta_tag = f"`{delta_labels[1]} - {delta_labels[0]}`" if len(runs) == 2 else None

    diff_counts = Counter(str(item.get("difficulty") or "unknown") for item in runs[0].rows)
    diff_order = ["challenging", "moderate", "simple"]
    ordered_diffs = [d for d in diff_order if d in diff_counts] + sorted(
        set(diff_counts) - set(diff_order)
    )
    diff_summary = ", ".join(f"`{diff_counts[d]}` {d}" for d in ordered_diffs)
    db_count = len({str(item["db_id"]) for item in runs[0].rows})

    meta0 = runs[0].scores["metadata"]
    gbv_ver = meta0["group_by_vibes_version"]
    sg_ver = meta0["sqlglot_version"]
    score_list = ", ".join(f"`{r.score_path.as_posix()}`" for r in runs)
    models_str = " vs. ".join(f"`{r.model}`" for r in runs)

    if len(runs) == 2 and {r["question_id"] for r in runs[0].rows} == {
        r["question_id"] for r in runs[1].rows
    }:
        intro = (
            f"Paired {'full-split ' if num_rows == 500 else ''}evaluation on "
            f"`birdsql/bird_mini_dev` (`{dialect}`), comparing {models_str} over the identical "
            f"`{num_rows}` questions."
        )
    else:
        intro = (
            f"Evaluation on `birdsql/bird_mini_dev` (`{dialect}`, `n = {num_rows}`): {models_str}."
        )

    split_prefix = f"full `{num_rows}`" if num_rows == 500 else f"`{num_rows}`"
    dataset_line = (
        f"* **Dataset & Split:** `birdsql/bird_mini_dev` (`{dialect}`, {split_prefix} rows: "
        f"{diff_summary} across `{db_count}` databases)"
    )
    extractor_line = (
        f"* **Extractor & Versions:** `{meta0['extractor']}`, "
        f"`group_by_vibes` `{gbv_ver}`, `sqlglot` `{sg_ver}`"
    )
    sections: list[list[str]] = [
        [heading, "", intro],
        [
            "### Run Metadata",
            "",
            dataset_line,
            f"* **{'Models Compared' if len(runs) >= 2 else 'Model'}:** {models_str}",
            extractor_line,
            f"* **Score Reports:** {score_list}",
        ],
        _render_headline_section(runs, delta_tag),
    ]
    comp_section = _render_component_matching_section(runs, delta_tag)
    if comp_section:
        sections.append(comp_section)
    sections.extend(
        [
            _render_difficulty_section(runs, short_labels),
            _render_database_section(runs, short_labels, dialect),
        ]
    )
    paired = _render_paired_section(runs, short_labels)
    if paired:
        sections.append(paired)
    sections.append(_render_failure_section(runs, delta_tag))
    sections.append(_render_style_section(runs))

    lines: list[str] = []
    for idx, block in enumerate(sections):
        if idx > 0:
            lines.append("")
        lines.extend(block)
    return lines


def _render_spider2_cohort_report(
    dialect: str, num_rows: int, runs: Sequence[ScoredRun]
) -> list[str]:
    """Render a Spider 2.0-Lite comparative evaluation report block."""
    dialect_label = _dialect_display(dialect)
    short_labels, _ = _short_labels([r.model for r in runs])
    first_meta = runs[0].scores["metadata"]
    extractor = first_meta.get("extractor", "extract_fenced_or_last_sql")
    gbv_ver = first_meta.get("group_by_vibes_version", group_by_vibes.__version__)
    sg_ver = first_meta.get("sqlglot_version", importlib.metadata.version("sqlglot"))

    models_vs = " vs. ".join(f"`{r.model}`" for r in runs)
    reports_list = ", ".join(f"`{r.score_path.as_posix()}`" for r in runs)

    all_dialects: list[str] = sorted(
        {d for r in runs for d in r.scores.get("by_dialect", {})}
    )
    dialect_counts = ", ".join(
        f"`{runs[0].scores['by_dialect'][d]['num_rows']}` {_dialect_display(d)}"
        for d in all_dialects
        if d in runs[0].scores.get("by_dialect", {})
    )
    unique_dbs = len({str(row.get("db_id", "")) for row in runs[0].rows})

    lines: list[str] = [
        f"## Spider 2.0-Lite Comparative Evaluation Report ({dialect_label}, n={num_rows})",
        "",
        f"Evaluation on `Spider 2.0-Lite` (`{dialect}`, `n = {num_rows}`): {models_vs}.",
        "",
        "### Run Metadata",
        "",
        f"* **Dataset & Split:** `xlang-ai/Spider2` (`spider2-lite`, `{num_rows}` rows: "
        f"{dialect_counts} across `{unique_dbs}` databases)",
        f"* **Models Compared:** {models_vs}",
        f"* **Extractor & Versions:** `{extractor}`, `group_by_vibes` `{gbv_ver}`, "
        f"`sqlglot` `{sg_ver}`",
        f"* **Score Reports:** {reports_list}",
        "",
        "### Headline Comparison",
        "",
    ]

    headers = ["Metric", *(f"`{r.model}`" for r in runs)]
    aligns = ["---", *("---:" for _ in runs)]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(aligns) + " |")

    def _agg_metrics(run: ScoredRun) -> dict[str, Any]:
        if "sql_bleu" in run.scores:
            sb = run.scores["sql_bleu"]
            vsr = run.scores["valid_sql_rate"]
            em = run.scores["exact_matching"]
            wd = run.scores["wildcard_detector"]
            return {
                "bleu": sb.get("bleu"),
                "parsed": int(sb.get("parsed_count", 0)),
                "valid_count": int(vsr.get("valid_sql_count", 0)),
                "valid_rate": float(vsr.get("valid_sql_rate", 0.0)),
                "em_count": int(em.get("exact_match_count", 0)),
                "em_rate": float(em.get("exact_match", 0.0)),
                "wild_count": int(wd.get("wildcard_count", 0)),
                "wild_parsed": int(wd.get("parsed_count", 0)),
                "wild_rate": wd.get("wildcard_rate"),
                "trunc": int(run.scores["metadata"].get("truncated_count", 0)),
            }
        ov = run.scores.get("overall", {})
        return {
            "bleu": ov.get("sql_bleu_weighted"),
            "parsed": int(ov.get("sql_bleu_parsed_count", 0)),
            "valid_count": int(ov.get("valid_sql_count", 0)),
            "valid_rate": float(ov.get("valid_sql_rate", 0.0)),
            "em_count": int(ov.get("exact_match_count", 0)),
            "em_rate": float(ov.get("exact_match", 0.0)),
            "wild_count": int(ov.get("wildcard_count", 0)),
            "wild_parsed": int(ov.get("wildcard_parsed_count", 0)),
            "wild_rate": ov.get("wildcard_rate"),
            "trunc": int(run.scores["metadata"].get("truncated_count", 0)),
        }

    aggs = [_agg_metrics(r) for r in runs]
    lines.append(
        "| **SQL-BLEU** | "
        + " | ".join(f"`{a['bleu']:.4f}`" if a["bleu"] is not None else "`n/a`" for a in aggs)
        + " |"
    )
    lines.append(
        "| **Parsed Queries (SQL-BLEU)** | "
        + " | ".join(
            f"`{a['parsed']}/{r.num_rows}` (`{a['parsed'] / r.num_rows * 100:.1f}%`)"
            for a, r in zip(aggs, runs, strict=True)
        )
        + " |"
    )
    lines.append(
        "| **Exact Match Accuracy** | "
        + " | ".join(
            f"`{a['em_rate'] * 100:.1f}%` (`{a['em_count']}/{r.num_rows}`)"
            for a, r in zip(aggs, runs, strict=True)
        )
        + " |"
    )
    lines.append(
        "| **Valid SQL Rate** | "
        + " | ".join(
            f"`{a['valid_rate'] * 100:.1f}%` (`{a['valid_count']}/{r.num_rows}`)"
            for a, r in zip(aggs, runs, strict=True)
        )
        + " |"
    )
    lines.append(
        "| **Wildcard Rate (`SELECT *`)** | "
        + " | ".join(
            (
                f"`{a['wild_rate'] * 100:.1f}%` (`{a['wild_count']}/{a['wild_parsed']}`)"
                if a["wild_rate"] is not None
                else "`n/a`"
            )
            for a in aggs
        )
        + " |"
    )
    lines.append(
        "| **Truncated Completions** | " + " | ".join(f"`{a['trunc']}`" for a in aggs) + " |"
    )

    if all_dialects:
        lines.extend(["", "### Breakdown by Dialect", ""])
        d_headers = ["Dialect", "Rows"]
        for lbl in short_labels:
            d_headers.append(f"{lbl} SQL-BLEU")
        for lbl in short_labels:
            d_headers.append(f"{lbl} Valid SQL")
        for lbl in short_labels:
            d_headers.append(f"{lbl} Exact Match")
        lines.append("| " + " | ".join(d_headers) + " |")
        d_aligns = ["---", "---:", *("---:" for _ in range(3 * len(runs)))]
        lines.append("| " + " | ".join(d_aligns) + " |")
        for d in all_dialects:
            d_rows = runs[0].scores.get("by_dialect", {}).get(d, {}).get("num_rows", 0)
            row_cells = [f"`{d}`", str(d_rows)]
            for r in runs:
                entry = r.scores.get("by_dialect", {}).get(d, {})
                bval = entry.get("sql_bleu", {}).get("bleu")
                row_cells.append(f"`{bval:.4f}`" if bval is not None else "`n/a`")
            for r in runs:
                entry = r.scores.get("by_dialect", {}).get(d, {})
                vsr = entry.get("valid_sql_rate", {})
                rate = vsr.get("valid_sql_rate")
                cnt = vsr.get("valid_sql_count", 0)
                row_cells.append(f"`{rate * 100:.1f}%` (`{cnt}`)" if rate is not None else "`n/a`")
            for r in runs:
                entry = r.scores.get("by_dialect", {}).get(d, {})
                em = entry.get("exact_matching", {})
                rate = em.get("exact_match")
                cnt = em.get("exact_match_count", 0)
                row_cells.append(f"`{rate * 100:.1f}%` (`{cnt}`)" if rate is not None else "`n/a`")
            lines.append("| " + " | ".join(row_cells) + " |")

    # Aggregated failure counts across dialects
    lines.extend(["", "### Failure Breakdown (`valid_sql_rate.failure_counts`)", ""])
    lines.append("| Failure Reason | " + " | ".join(f"`{r.model}`" for r in runs) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in runs) + " |")
    per_run_failures: list[Counter[str]] = []
    for r in runs:
        counts: Counter[str] = Counter()
        if "valid_sql_rate" in r.scores:
            counts.update(r.scores["valid_sql_rate"].get("failure_counts", {}))
        else:
            for d_entry in r.scores.get("by_dialect", {}).values():
                counts.update(d_entry.get("valid_sql_rate", {}).get("failure_counts", {}))
        per_run_failures.append(counts)
    for reason in FAILURE_KEY_ORDER:
        cells = " | ".join(f"`{c.get(reason, 0)}`" for c in per_run_failures)
        lines.append(f"| `{reason}` | {cells} |")

    return lines


def _update_readme_markdown(
    readme_path: Path,
    bird_block: str,
    spider2_block: str = "",
) -> None:
    content = readme_path.read_text(encoding="utf-8")
    if bird_block:
        start_match = re.search(
            r"^## (?:Comparative|Sample) Evaluation Report\b", content, flags=re.MULTILINE
        )
        if start_match:
            bird_rest = content[start_match.start() :]
            bird_next_h2 = re.search(r"^## ", bird_rest[3:], flags=re.MULTILINE)
            bird_takeaway = re.search(
                r"^### Key Comparative Takeaways\b", bird_rest, flags=re.MULTILINE
            )
            if bird_takeaway and (
                not bird_next_h2 or bird_takeaway.start() < 3 + bird_next_h2.start()
            ):
                content = (
                    content[: start_match.start()]
                    + bird_block.rstrip()
                    + "\n\n"
                    + content[start_match.start() + bird_takeaway.start() :]
                )
            elif bird_next_h2:
                content = (
                    content[: start_match.start()]
                    + bird_block.rstrip()
                    + "\n\n"
                    + content[start_match.start() + 3 + bird_next_h2.start() :]
                )
            else:
                content = content[: start_match.start()] + bird_block.rstrip() + "\n"
        else:
            content = (
                content.rstrip()
                + "\n\n"
                + bird_block.rstrip()
                + "\n\n### Key Comparative Takeaways\n\n"
                + "* Update takeaways based on the tables above.\n"
            )

    if spider2_block:
        s2_start = re.search(
            r"^## Spider 2\.0-Lite Comparative Evaluation Report\b", content, flags=re.MULTILINE
        )
        if s2_start:
            rest = content[s2_start.start() :]
            s2_takeaway = re.search(
                r"^### (?:Key Comparative|Spider 2\.0-Lite) Takeaways\b",
                rest,
                flags=re.MULTILINE,
            )
            next_h2 = re.search(r"^## ", rest[3:], flags=re.MULTILINE)
            if s2_takeaway and (not next_h2 or s2_takeaway.start() < 3 + next_h2.start()):
                end_pos = s2_start.start() + s2_takeaway.start()
                content = (
                    content[: s2_start.start()]
                    + spider2_block.rstrip()
                    + "\n\n"
                    + content[end_pos:]
                )
            elif next_h2:
                end_pos = s2_start.start() + 3 + next_h2.start()
                content = (
                    content[: s2_start.start()]
                    + spider2_block.rstrip()
                    + "\n\n"
                    + content[end_pos:]
                )
            else:
                content = content[: s2_start.start()] + spider2_block.rstrip() + "\n"
        else:
            s2_comp_match = re.search(
                r"^## Comparison with Official Spider 2\.0-Lite Benchmark Evaluation\b",
                content,
                flags=re.MULTILINE,
            )
            s2_with_stub = (
                spider2_block.rstrip()
                + "\n\n### Key Comparative Takeaways\n\n"
                + "* Update takeaways based on the tables above.\n"
            )
            if s2_comp_match:
                content = (
                    content[: s2_comp_match.start()]
                    + s2_with_stub
                    + "\n"
                    + content[s2_comp_match.start() :]
                )
            else:
                content = content.rstrip() + "\n\n" + s2_with_stub

    readme_path.write_text(content, encoding="utf-8")


def cmd_run(root: Path, *, update_readme: bool, include_probes: bool) -> int:
    """Re-score fixture + BIRD/Spider 2.0-Lite logs and optionally update `benchmark/README.md`."""
    sample_in = root / "benchmark" / "fixtures" / "bird_sample.jsonl"
    sample_out = root / "benchmark" / "logs" / "bird_sample_scores.json"
    _run_bird_score(root, sample_in, sample_out)

    logs_dir = root / "benchmark" / "logs"
    jsonl_files = sorted(logs_dir.glob("*.jsonl")) if logs_dir.is_dir() else []
    runs: list[ScoredRun] = []

    for jsonl_path in jsonl_files:
        if jsonl_path.stem.endswith("_probe") and not include_probes:
            continue
        rows = _load_jsonl(jsonl_path)
        if not rows:
            continue
        benchmark = _detect_benchmark(jsonl_path, rows)
        score_path = jsonl_path.with_name(f"{jsonl_path.stem}_scores.json")
        scores = _run_benchmark_score(root, benchmark, jsonl_path, score_path)
        raw_dialect = str(scores["metadata"]["dialect"])
        dialect = raw_dialect if raw_dialect == "multi" else normalize_dialect(raw_dialect)
        model = str(rows[0].get("model") or jsonl_path.stem)
        if rows[0].get("enable_thinking") is False:
            model = f"{model} (thinking off)"
        runs.append(
            ScoredRun(
                stem=jsonl_path.stem,
                jsonl_path=jsonl_path.relative_to(root),
                score_path=score_path.relative_to(root),
                model=model,
                dialect=dialect,
                num_rows=len(rows),
                rows=rows,
                scores=scores,
                benchmark=benchmark,
            )
        )

    bird_cohorts: dict[tuple[str, int], list[ScoredRun]] = defaultdict(list)
    spider2_cohorts: dict[tuple[str, int], list[ScoredRun]] = defaultdict(list)
    for run in runs:
        if run.benchmark == "spider2-lite":
            spider2_cohorts[(run.dialect, run.num_rows)].append(run)
        else:
            bird_cohorts[(run.dialect, run.num_rows)].append(run)

    bird_blocks: list[str] = []
    for (dialect, num_rows), cohort_runs in sorted(
        bird_cohorts.items(), key=lambda item: (item[0][0], -item[0][1])
    ):
        cohort_runs_sorted = sorted(cohort_runs, key=_run_sort_key)
        bird_blocks.append("\n".join(_render_cohort_report(dialect, num_rows, cohort_runs_sorted)))

    spider2_blocks: list[str] = []
    for (dialect, num_rows), cohort_runs in sorted(
        spider2_cohorts.items(), key=lambda item: (item[0][0], -item[0][1])
    ):
        cohort_runs_sorted = sorted(cohort_runs, key=_run_sort_key)
        spider2_blocks.append(
            "\n".join(_render_spider2_cohort_report(dialect, num_rows, cohort_runs_sorted))
        )

    bird_block = "\n\n".join(bird_blocks)
    spider2_block = "\n\n".join(spider2_blocks)
    total_cohorts = len(bird_cohorts) + len(spider2_cohorts)
    if update_readme:
        _update_readme_markdown(
            root / "benchmark" / "README.md",
            bird_block,
            spider2_block=spider2_block,
        )
        print(
            f"Updated benchmark/README.md across {len(runs)} log run(s) "
            f"and {total_cohorts} cohort(s); refreshed {sample_out.relative_to(root)}."
        )
    else:
        print("\n\n".join(b for b in (bird_block, spider2_block) if b))
    return 0


def cmd_verify(root: Path, *, include_probes: bool) -> int:
    """Verify score freshness, evaluator coverage, and `benchmark/README.md` hygiene."""
    gbv_ver = group_by_vibes.__version__
    sqlglot_ver = importlib.metadata.version("sqlglot")
    expected = set(_expected_evaluators())
    errors: list[str] = []

    sample_in = root / "benchmark" / "fixtures" / "bird_sample.jsonl"
    sample_score = root / "benchmark" / "logs" / "bird_sample_scores.json"
    score_targets: list[tuple[Path, Path]] = [(sample_in, sample_score)]

    logs_dir = root / "benchmark" / "logs"
    for jsonl_path in sorted(logs_dir.glob("*.jsonl")) if logs_dir.is_dir() else []:
        if jsonl_path.stem.endswith("_probe") and not include_probes:
            continue
        score_targets.append((jsonl_path, jsonl_path.with_name(f"{jsonl_path.stem}_scores.json")))

    readme_path = root / "benchmark" / "README.md"
    readme = readme_path.read_text(encoding="utf-8")

    for jsonl_path, score_path in score_targets:
        rel_score = score_path.relative_to(root).as_posix()
        if not score_path.is_file():
            errors.append(f"Missing score file: {rel_score}")
            continue
        rows = _load_jsonl(jsonl_path)
        payload = json.loads(score_path.read_text(encoding="utf-8"))
        meta = payload.get("metadata", {})
        if meta.get("group_by_vibes_version") != gbv_ver:
            errors.append(
                f"{rel_score}: version {meta.get('group_by_vibes_version')!r} != {gbv_ver!r}"
            )
        if meta.get("sqlglot_version") != sqlglot_ver:
            errors.append(
                f"{rel_score}: sqlglot {meta.get('sqlglot_version')!r} != {sqlglot_ver!r}"
            )
        if meta.get("num_rows") != len(rows):
            errors.append(f"{rel_score}: num_rows {meta.get('num_rows')} != {len(rows)}")
        if jsonl_path.stat().st_mtime > score_path.stat().st_mtime:
            errors.append(f"{rel_score}: older than {jsonl_path.relative_to(root).as_posix()}")
        missing = sorted(expected - _score_eval_keys(payload))
        if missing:
            errors.append(f"{rel_score}: missing evaluators {missing}")
        if rel_score not in readme:
            errors.append(f"benchmark/README.md missing reference to {rel_score}")

    version_matches = EXTRACTOR_VERSIONS_RE.findall(readme)
    if not version_matches:
        errors.append(
            "benchmark/README.md missing `* **Extractor & Versions:**` line "
            "reporting latest versions"
        )
    else:
        for _extractor, reported_gbv, reported_sqlglot in version_matches:
            if reported_gbv != gbv_ver:
                errors.append(
                    f"benchmark/README.md group_by_vibes version {reported_gbv!r} != {gbv_ver!r}"
                )
            if reported_sqlglot != sqlglot_ver:
                errors.append(
                    f"benchmark/README.md sqlglot version {reported_sqlglot!r} != {sqlglot_ver!r}"
                )

    for term in FORBIDDEN_README_SUBSTRINGS:
        if term in readme:
            errors.append(f"benchmark/README.md contains forbidden substring: {term!r}")
    if "llmsql" in readme.lower():
        errors.append("benchmark/README.md contains forbidden `llmsql` reference")
    banned_hits = BANNED_WORD_RE.findall(readme)
    if banned_hits:
        errors.append(f"benchmark/README.md contains banned words: {sorted(set(banned_hits))}")
    errors.extend(_check_headline_sql_bleu_order(readme))

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"VERIFY=OK files={len(score_targets)} gbv={gbv_ver} "
        f"sqlglot={sqlglot_ver} lines={len(readme.splitlines())}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synchronize benchmark/logs scores and benchmark/README.md with group-by-vibes."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="Audit exported evaluators vs bird_eval.py and log files.")

    run_p = sub.add_parser("run", help="Re-score logs and render or update benchmark/README.md.")
    run_p.add_argument(
        "--update-readme",
        action="store_true",
        help="Write rendered comparative report sections back into benchmark/README.md.",
    )
    run_p.add_argument(
        "--include-probes",
        action="store_true",
        help="Include `*_probe.jsonl` files when scoring and rendering.",
    )

    ver_p = sub.add_parser(
        "verify", help="Verify score freshness, evaluator coverage, and README hygiene."
    )
    ver_p.add_argument(
        "--include-probes",
        action="store_true",
        help="Require fresh scores and README links for `*_probe.jsonl` files as well.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = _repo_root()
    if args.command == "audit":
        return cmd_audit(root)
    if args.command == "run":
        return cmd_run(
            root,
            update_readme=bool(args.update_readme),
            include_probes=bool(args.include_probes),
        )
    if args.command == "verify":
        return cmd_verify(root, include_probes=bool(args.include_probes))
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

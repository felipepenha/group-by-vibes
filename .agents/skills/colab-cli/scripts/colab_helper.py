#!/usr/bin/env python3
"""Stdlib-only helper for resolving `google-colab-cli`, validating `colab.toml`,
planning Colab runs, and building filtered sync archives.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import tarfile
import tomllib
from typing import Any

COLAB_CLI_PACKAGE = "google-colab-cli==0.8.0"
SUPPORTED_GPUS = ("T4", "L4", "G4", "H100", "A100")
SUPPORTED_TPUS = ("V5E1", "V6E1")
SINGLE_SHAPE_ACCELERATORS = frozenset({"L4", "V5E1", "V6E1"})
SYNC_EXCLUDES = (".venv", ".git", "__pycache__", ".pytest_cache", "*.pyc")
_PRUNE_DIRS = frozenset({".venv", ".git"})
_ARCHIVE_PRUNE_DIRS = frozenset({".venv", ".git", "__pycache__", ".pytest_cache"})
_CONFIG_SUBDIRS = frozenset({"config", "configs", ".colab"})
_REQ_SPLIT_RE = re.compile(r"[\s\[=<>!~;@]")
_PEP503_RE = re.compile(r"[-_.]+")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STRUCTURED_PROGRESS_RE = re.compile(
    r"\[PROGRESS\]\s*(?P<pct>\d+(?:\.\d+)?)%"
    r"(?:\s*\(\s*(?P<done>\d+)\s*/\s*(?P<total>\d+)\s*\))?",
    re.IGNORECASE,
)
_TQDM_PROGRESS_RE = re.compile(
    r"(?P<pct>\d+(?:\.\d+)?)%\s*\|[^|]*\|\s*(?P<done>\d+)\s*/\s*(?P<total>\d+)"
)
_PERCENT_RE = re.compile(r"(?<!\d)(?P<pct>100(?:\.0+)?|\d{1,2}(?:\.\d+)?)\s*%")
_LABELED_FRACTION_RE = re.compile(
    r"(?:\b(?:epoch|step|batch|iter(?:ation)?|item|sample|cell|chunk|shard|task|job)s?\s*[:#]?\s*"
    r"(?P<done>\d+)\s*/\s*(?P<total>\d+)\b"
    r"|[\[(]\s*(?P<done_b>\d+)\s*/\s*(?P<total_b>\d+)\s*[\])])",
    re.IGNORECASE,
)


class ColabCLINotFoundError(RuntimeError):
    """Raised when neither `colab`, `uvx`, nor `uv` can be resolved."""


class ConfigValidationError(ValueError):
    """Raised when `colab.toml` contains invalid or incomplete settings."""


def _normalize_pkg_name(requirement: str) -> str:
    raw = requirement.strip()
    if not raw:
        return ""
    name = _REQ_SPLIT_RE.split(raw, maxsplit=1)[0]
    return _PEP503_RE.sub("-", name).lower()


def pyproject_declares_colab(pyproject_path: Path) -> bool:
    """Return True if `pyproject.toml` declares `google-colab-cli`."""
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False

    candidates: list[str] = []

    project = data.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            candidates.extend(item for item in deps if isinstance(item, str))
        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group in opt_deps.values():
                if isinstance(group, list):
                    candidates.extend(item for item in group if isinstance(item, str))

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group in dep_groups.values():
            if isinstance(group, list):
                candidates.extend(item for item in group if isinstance(item, str))

    tool = data.get("tool")
    if isinstance(tool, dict):
        uv_cfg = tool.get("uv")
        if isinstance(uv_cfg, dict):
            dev_deps = uv_cfg.get("dev-dependencies")
            if isinstance(dev_deps, list):
                candidates.extend(item for item in dev_deps if isinstance(item, str))

    return any(_normalize_pkg_name(req) == "google-colab-cli" for req in candidates)


def resolve_colab_cmd(
    cwd: Path | None = None,
    env_path: str | None = None,
) -> tuple[list[str], str]:
    """Resolve the command prefix to invoke `google-colab-cli`.

    Resolution order:
    1. `colab` already on `PATH`
    2. Project `.venv/bin/colab` or `pyproject.toml` declaring `google-colab-cli`
    3. `uvx --from google-colab-cli==0.8.0 colab`
    4. `uv tool run --from google-colab-cli==0.8.0 colab`
    """
    search_path = env_path if env_path is not None else os.environ.get("PATH", "")

    if shutil.which("colab", path=search_path):
        return (["colab"], "path")

    uv_bin = shutil.which("uv", path=search_path)
    cur = (cwd or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent

    while True:
        venv_colab = cur / ".venv" / "bin" / "colab"
        if venv_colab.is_file() and os.access(venv_colab, os.X_OK):
            if uv_bin:
                return (["uv", "run", "colab"], "project-venv-uv")
            return ([str(venv_colab)], "project-venv")

        pyproject = cur / "pyproject.toml"
        if pyproject.is_file() and pyproject_declares_colab(pyproject):
            if uv_bin:
                return (["uv", "run", "colab"], "project-pyproject-uv")

        if pyproject.is_file() or (cur / ".git").exists() or cur == cur.parent:
            break
        cur = cur.parent

    if shutil.which("uvx", path=search_path):
        return (["uvx", "--from", COLAB_CLI_PACKAGE, "colab"], "uvx")

    if uv_bin:
        return (["uv", "tool", "run", "--from", COLAB_CLI_PACKAGE, "colab"], "uv-tool-run")

    raise ColabCLINotFoundError(
        "Could not find 'colab', 'uvx', or 'uv' on PATH. "
        f"Install uv and run 'uv tool install {COLAB_CLI_PACKAGE}' "
        f"(or 'pipx install {COLAB_CLI_PACKAGE}')."
    )


def discover_colab_toml(target_dir: Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Search `target_dir` tree (pruning `.venv`/`.git`), then ancestors up to repo root."""
    target_resolved = target_dir.resolve()
    if target_resolved.is_file():
        target_resolved = target_resolved.parent

    matches: list[Path] = []
    for root_str, dirnames, filenames in os.walk(target_resolved):
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNE_DIRS)
        if "colab.toml" in filenames:
            matches.append(Path(root_str) / "colab.toml")

    if len(matches) > 1:
        return {
            "status": "multiple",
            "matches": sorted(str(p) for p in matches),
            "config_path": None,
            "project_dir": None,
        }

    config_path: Path | None = matches[0] if len(matches) == 1 else None

    if config_path is None:
        stop_root = repo_root.resolve() if repo_root is not None else None
        cur = target_resolved
        while True:
            if cur != target_resolved:
                candidate = cur / "colab.toml"
                if candidate.is_file():
                    config_path = candidate
                    break
            if stop_root is not None:
                if cur == stop_root:
                    break
            elif (cur / ".git").exists():
                break
            if cur == cur.parent:
                break
            cur = cur.parent

    if config_path is None:
        return {
            "status": "missing",
            "matches": [],
            "config_path": None,
            "project_dir": None,
        }

    if (
        config_path.parent != target_resolved
        and target_resolved in config_path.parent.parents
        and (
            (target_resolved / "pyproject.toml").is_file()
            or config_path.parent.name in _CONFIG_SUBDIRS
        )
    ):
        project_dir = target_resolved
    else:
        project_dir = config_path.parent

    return {
        "status": "found",
        "matches": [str(config_path)],
        "config_path": str(config_path),
        "project_dir": str(project_dir),
    }


def _expect_dict(data: dict[str, Any], key: str) -> dict[str, Any]:
    val = data.get(key, {})
    if not isinstance(val, dict):
        raise ConfigValidationError(f"[{key}] must be a TOML table.")
    return val


def _expect_bool(table: dict[str, Any], section: str, key: str, default: bool) -> bool:
    val = table.get(key, default)
    if not isinstance(val, bool):
        raise ConfigValidationError(f"[{section}].{key} must be a boolean.")
    return val


def _expect_optional_str(table: dict[str, Any], section: str, key: str) -> str | None:
    if key not in table or table[key] is None:
        return None
    val = table[key]
    if not isinstance(val, str) or not val.strip():
        raise ConfigValidationError(f"[{section}].{key} must be a non-empty string.")
    return val.strip()


def load_and_validate_config(config_path: Path) -> dict[str, Any]:
    """Load and validate `colab.toml`, returning normalized settings and CLI flags."""
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigValidationError(f"Invalid TOML in {config_path}: {exc}") from exc

    session_tbl = _expect_dict(raw, "session")
    resource_tbl = _expect_dict(raw, "resource")
    run_tbl = _expect_dict(raw, "run")

    name = _expect_optional_str(session_tbl, "session", "name")
    lifecycle = session_tbl.get("lifecycle", "persistent")
    if not isinstance(lifecycle, str) or lifecycle not in {"persistent", "ephemeral"}:
        raise ConfigValidationError(
            "[session].lifecycle must be 'persistent' or 'ephemeral'."
        )

    res_type = resource_tbl.get("type", "cpu")
    if not isinstance(res_type, str) or res_type.lower() not in {"cpu", "gpu", "tpu"}:
        raise ConfigValidationError("[resource].type must be 'cpu', 'gpu', or 'tpu'.")
    res_type = res_type.lower()

    accelerator = _expect_optional_str(resource_tbl, "resource", "accelerator")
    if res_type == "cpu":
        if accelerator is not None:
            raise ConfigValidationError(
                "[resource].accelerator must not be set when type = 'cpu'."
            )
    elif res_type == "gpu":
        if accelerator is None:
            raise ConfigValidationError(
                "[resource].accelerator is required when type = 'gpu'."
            )
        accelerator = accelerator.upper()
        if accelerator not in SUPPORTED_GPUS:
            raise ConfigValidationError(
                f"Unsupported GPU accelerator {accelerator!r}. "
                f"Supported: {', '.join(SUPPORTED_GPUS)}."
            )
    else:
        if accelerator is None:
            raise ConfigValidationError(
                "[resource].accelerator is required when type = 'tpu'."
            )
        accelerator = accelerator.upper()
        if accelerator not in SUPPORTED_TPUS:
            raise ConfigValidationError(
                f"Unsupported TPU accelerator {accelerator!r}. "
                f"Supported: {', '.join(SUPPORTED_TPUS)}."
            )

    high_mem = _expect_bool(resource_tbl, "resource", "high_mem", False)

    warnings: list[str] = []
    resource_flags: list[str] = []
    if res_type == "gpu":
        resource_flags.extend(["--gpu", accelerator])
    elif res_type == "tpu":
        resource_flags.extend(["--tpu", accelerator])

    if high_mem:
        if accelerator in SINGLE_SHAPE_ACCELERATORS:
            warnings.append(
                f"--high-mem is ignored for single-shape accelerator {accelerator}; omitting flag."
            )
        else:
            resource_flags.append("--high-mem")

    entrypoint = _expect_optional_str(run_tbl, "run", "entrypoint")
    install_pyproject = _expect_bool(run_tbl, "run", "install_pyproject", False)
    sync_dir = _expect_bool(run_tbl, "run", "sync_dir", False)
    remote_dir = run_tbl.get("remote_dir", "/content/app")
    if not isinstance(remote_dir, str) or not remote_dir.strip():
        raise ConfigValidationError("[run].remote_dir must be a non-empty string.")
    remote_dir = remote_dir.strip()

    return {
        "session": {"name": name, "lifecycle": lifecycle},
        "resource": {
            "type": res_type,
            "accelerator": accelerator,
            "high_mem": high_mem,
        },
        "run": {
            "entrypoint": entrypoint,
            "install_pyproject": install_pyproject,
            "sync_dir": sync_dir,
            "remote_dir": remote_dir,
        },
        "resource_flags": resource_flags,
        "warnings": warnings,
    }


def _resolve_entrypoint_path(
    entrypoint: str,
    project_dir: Path,
    config_dir: Path | None,
) -> Path:
    candidate = project_dir / entrypoint
    if candidate.exists() or config_dir is None:
        return candidate
    fallback = config_dir / entrypoint
    if fallback.exists():
        return fallback
    return candidate


def build_execution_plan(
    config: dict[str, Any],
    project_dir: Path,
    colab_cmd: list[str],
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Build ordered CLI steps for a validated `colab.toml` configuration."""
    session = config["session"]
    run_cfg = config["run"]
    resource_flags = list(config["resource_flags"])
    warnings = list(config.get("warnings", []))

    name = session["name"]
    lifecycle = session["lifecycle"]
    session_args = ["-s", name] if name else []

    entrypoint = run_cfg["entrypoint"]
    install_pyproject = run_cfg["install_pyproject"]
    sync_dir = run_cfg["sync_dir"]
    remote_dir = run_cfg["remote_dir"]

    entrypoint_path = (
        _resolve_entrypoint_path(entrypoint, project_dir, config_dir)
        if entrypoint
        else None
    )
    pyproject_path = project_dir / "pyproject.toml"
    has_pyproject = pyproject_path.is_file()
    is_ipynb = bool(entrypoint and entrypoint.endswith(".ipynb"))

    needs_managed_flow = sync_dir or (install_pyproject and has_pyproject) or is_ipynb

    if lifecycle == "ephemeral" and not needs_managed_flow and entrypoint_path is not None:
        return {
            "mode": "ephemeral-run",
            "steps": [
                {
                    "action": "run",
                    "cmd": [*colab_cmd, "run", *resource_flags, *session_args, str(entrypoint_path)],
                }
            ],
            "stop_on_exit": False,
            "warnings": warnings,
        }

    steps: list[dict[str, Any]] = [
        {
            "action": "new",
            "cmd": [*colab_cmd, "new", *session_args, *resource_flags],
        }
    ]

    if sync_dir:
        remote_tar = "/content/.colab_sync.tar.gz"
        steps.append(
            {
                "action": "archive",
                "project_dir": str(project_dir),
                "excludes": list(SYNC_EXCLUDES),
            }
        )
        steps.append(
            {
                "action": "upload",
                "cmd": [*colab_cmd, "upload", *session_args, "<tmp_tar>", remote_tar],
            }
        )
        extract_script = (
            f"!mkdir -p {shlex.quote(remote_dir)} && "
            f"tar --warning=no-unknown-keyword -xzf {remote_tar} -C {shlex.quote(remote_dir)}"
        )
        steps.append(
            {
                "action": "extract",
                "cmd": [*colab_cmd, "exec", *session_args],
                "stdin": extract_script,
            }
        )
        steps.append(
            {
                "action": "rm",
                "cmd": [*colab_cmd, "rm", *session_args, remote_tar],
            }
        )

    if install_pyproject and has_pyproject:
        steps.append(
            {
                "action": "install",
                "cmd": [*colab_cmd, "install", *session_args, "-r", str(pyproject_path)],
            }
        )

    if entrypoint_path is not None:
        if sync_dir and not is_ipynb:
            exec_script = (
                f"!cd {shlex.quote(remote_dir)} && python {shlex.quote(entrypoint)}"
            )
            steps.append(
                {
                    "action": "exec",
                    "cmd": [*colab_cmd, "exec", *session_args],
                    "stdin": exec_script,
                }
            )
        else:
            steps.append(
                {
                    "action": "exec",
                    "cmd": [*colab_cmd, "exec", *session_args, "-f", str(entrypoint_path)],
                }
            )

    stop_on_exit = lifecycle == "ephemeral"
    if stop_on_exit:
        steps.append(
            {
                "action": "stop",
                "cmd": [*colab_cmd, "stop", *session_args],
            }
        )

    return {
        "mode": "ephemeral-managed" if stop_on_exit else "persistent",
        "steps": steps,
        "stop_on_exit": stop_on_exit,
        "warnings": warnings,
    }


def build_sync_archive(project_dir: Path, output_tar_gz: Path) -> Path:
    """Create a `.tar.gz` archive of `project_dir` excluding cache/VCS artifacts."""
    project_resolved = project_dir.resolve()
    output_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_tar_gz, "w:gz") as tf:
        for root_str, dirnames, filenames in os.walk(project_resolved):
            dirnames[:] = sorted(d for d in dirnames if d not in _ARCHIVE_PRUNE_DIRS)
            root_path = Path(root_str)
            if root_path != project_resolved:
                rel_dir = root_path.relative_to(project_resolved).as_posix()
                tf.add(root_path, arcname=rel_dir, recursive=False)
            for filename in sorted(filenames):
                if filename.endswith(".pyc"):
                    continue
                file_path = root_path / filename
                rel_file = file_path.relative_to(project_resolved).as_posix()
                tf.add(file_path, arcname=rel_file, recursive=False)
    return output_tar_gz


def format_progress_bar(percent: float | None, width: int = 20) -> str:
    """Render a fixed-width Unicode progress bar for a 0..100 percentage."""
    if percent is None:
        return f"[{'░' * width}]"
    clamped = max(0.0, min(100.0, float(percent)))
    filled = int(round((clamped / 100.0) * width))
    return f"[{'█' * filled}{'░' * (width - filled)}]"


def parse_progress_text(text: str, width: int = 20) -> dict[str, Any]:
    """Extract the latest batch job progress snapshot from streamed log text.

    Recognizes (in priority order per line, scanning from newest to oldest):
    1. Structured `[PROGRESS] 42.5% (85/200) ...` lines
    2. `tqdm` progress bars (`42%|████| 85/200 [...]`)
    3. Labeled counters or bracketed ratios (`Epoch 3/10`, `Step 45/100`, `(85/200)`)
    4. Generic percentages (`65%`, `65.5%`)
    """
    cleaned = _ANSI_ESCAPE_RE.sub("", text)
    # Split on both newlines and carriage returns so overwritten tqdm lines are preserved.
    segments = [seg.strip() for seg in re.split(r"[\r\n]+", cleaned) if seg.strip()]

    for line in reversed(segments):
        m = _STRUCTURED_PROGRESS_RE.search(line)
        if m:
            pct = max(0.0, min(100.0, float(m.group("pct"))))
            done = int(m.group("done")) if m.group("done") is not None else None
            total = int(m.group("total")) if m.group("total") is not None else None
            return {
                "found": True,
                "percent": round(pct, 1),
                "completed": done,
                "total": total,
                "bar": format_progress_bar(pct, width=width),
                "source": "structured",
                "line": line,
            }

        m = _TQDM_PROGRESS_RE.search(line)
        if m:
            done = int(m.group("done"))
            total = int(m.group("total"))
            pct = (done / total * 100.0) if total > 0 else float(m.group("pct"))
            pct = max(0.0, min(100.0, pct))
            return {
                "found": True,
                "percent": round(pct, 1),
                "completed": done,
                "total": total,
                "bar": format_progress_bar(pct, width=width),
                "source": "tqdm",
                "line": line,
            }

        frac_matches = list(_LABELED_FRACTION_RE.finditer(line))
        pct_matches = list(_PERCENT_RE.finditer(line))
        if frac_matches:
            fm = frac_matches[-1]
            done_str = fm.group("done") or fm.group("done_b")
            total_str = fm.group("total") or fm.group("total_b")
            done = int(done_str)
            total = int(total_str)
            if total > 0 and done <= total:
                pct = float(pct_matches[-1].group("pct")) if pct_matches else (done / total * 100.0)
                pct = max(0.0, min(100.0, pct))
                return {
                    "found": True,
                    "percent": round(pct, 1),
                    "completed": done,
                    "total": total,
                    "bar": format_progress_bar(pct, width=width),
                    "source": "counter",
                    "line": line,
                }

        if pct_matches:
            pct = max(0.0, min(100.0, float(pct_matches[-1].group("pct"))))
            return {
                "found": True,
                "percent": round(pct, 1),
                "completed": None,
                "total": None,
                "bar": format_progress_bar(pct, width=width),
                "source": "percent",
                "line": line,
            }

    return {
        "found": False,
        "percent": None,
        "completed": None,
        "total": None,
        "bar": format_progress_bar(None, width=width),
        "source": None,
        "line": segments[-1] if segments else None,
    }


def format_progress_summary(snapshot: dict[str, Any]) -> str:
    """Format a parsed progress snapshot into a single human-readable monitor line."""
    bar = snapshot["bar"]
    pct = snapshot["percent"]
    done = snapshot["completed"]
    total = snapshot["total"]
    if pct is None:
        return f"{bar} N/A (waiting for progress output)"
    if done is not None and total is not None:
        return f"{bar} {pct:.1f}% ({done}/{total})"
    return f"{bar} {pct:.1f}%"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab CLI skill helper")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_resolve = sub.add_parser("resolve", help="Resolve the colab CLI invocation")
    p_resolve.add_argument("--cwd", type=Path, default=None)
    p_resolve.add_argument("--json", action="store_true", dest="as_json")

    p_plan = sub.add_parser("plan", help="Discover colab.toml and print execution plan")
    p_plan.add_argument("target_dir", type=Path)
    p_plan.add_argument("--cwd", type=Path, default=None)

    p_archive = sub.add_parser("archive", help="Create a filtered tar.gz sync archive")
    p_archive.add_argument("project_dir", type=Path)
    p_archive.add_argument("output_tar_gz", type=Path)

    p_progress = sub.add_parser(
        "progress",
        help="Parse latest batch job progress percentage from a log file (or stdin with '-')",
    )
    p_progress.add_argument("log_file", type=str)
    p_progress.add_argument("--width", type=int, default=20)
    p_progress.add_argument("--json", action="store_true", dest="as_json")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.subcommand == "resolve":
        try:
            cmd, source = resolve_colab_cmd(cwd=args.cwd)
        except ColabCLINotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps({"cmd": cmd, "source": source}, indent=2))
        else:
            print(" ".join(shlex.quote(part) for part in cmd))
        return 0

    if args.subcommand == "plan":
        discovery = discover_colab_toml(args.target_dir)
        payload: dict[str, Any] = {"discovery": discovery}
        if discovery["status"] != "found":
            print(json.dumps(payload, indent=2))
            return 0
        try:
            config_path = Path(discovery["config_path"])
            project_dir = Path(discovery["project_dir"])
            config = load_and_validate_config(config_path)
            cmd, source = resolve_colab_cmd(cwd=args.cwd or project_dir)
            plan = build_execution_plan(
                config=config,
                project_dir=project_dir,
                colab_cmd=cmd,
                config_dir=config_path.parent,
            )
            payload.update({"cli": {"cmd": cmd, "source": source}, "config": config, "plan": plan})
            print(json.dumps(payload, indent=2))
            return 0
        except (ColabCLINotFoundError, ConfigValidationError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    if args.subcommand == "archive":
        build_sync_archive(args.project_dir, args.output_tar_gz)
        print(str(args.output_tar_gz))
        return 0

    if args.subcommand == "progress":
        if args.log_file == "-":
            raw_text = sys.stdin.read()
        else:
            log_path = Path(args.log_file)
            if not log_path.is_file():
                print(f"Log file not found: {log_path}", file=sys.stderr)
                return 1
            raw_text = log_path.read_text(encoding="utf-8", errors="replace")
        snapshot = parse_progress_text(raw_text, width=max(4, args.width))
        if args.as_json:
            print(json.dumps(snapshot, indent=2))
        else:
            print(format_progress_summary(snapshot))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

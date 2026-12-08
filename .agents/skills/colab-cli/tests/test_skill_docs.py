"""Offline tests for colab-cli skill documentation, links, and bundled example."""

from __future__ import annotations

import ast
import contextlib
import io
from pathlib import Path
import re
import sys
import tomllib
import types
import unittest

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_helper  # noqa: E402

_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_CODE_BLOCK_RE = re.compile(r"```(?:bash|sh|zsh)?\n(.*?)```", re.DOTALL)


class SkillDocsTests(unittest.TestCase):
    def test_skill_frontmatter(self) -> None:
        text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"), "SKILL.md must start with YAML frontmatter")
        end_idx = text.find("\n---\n", 4)
        self.assertGreater(end_idx, 0, "SKILL.md frontmatter must be closed")
        frontmatter = text[4:end_idx]
        self.assertRegex(frontmatter, r"(?m)^name:\s*colab-cli\s*$")
        self.assertRegex(frontmatter, r"(?m)^description:\s*.+$")
        self.assertRegex(frontmatter, r"(?m)^license:\s*.+$")
        compat_match = re.search(r"(?m)^compatibility:\s*(.+)$", frontmatter)
        self.assertIsNotNone(compat_match, "SKILL.md frontmatter must declare compatibility")
        assert compat_match is not None
        self.assertLessEqual(len(compat_match.group(1).strip()), 500)
        self.assertRegex(frontmatter, r"(?m)^metadata:\s*$")
        self.assertRegex(frontmatter, r"(?m)^\s+author:\s*felipepenha\s*$")
        self.assertRegex(frontmatter, r'(?m)^\s+version:\s*"\d+\.\d+\.\d+"\s*$')
        self.assertRegex(
            frontmatter,
            r"(?m)^\s+repository:\s*https://github\.com/felipepenha/agents\s*$",
        )

    def test_license_file_present(self) -> None:
        license_path = SKILL_DIR / "LICENSE"
        self.assertTrue(license_path.is_file(), "Skill directory must include a sibling LICENSE file")
        self.assertIn("MIT License", license_path.read_text(encoding="utf-8"))

    def test_no_stale_repo_or_hardcoded_uv_run_assumptions(self) -> None:
        for doc_name in ("SKILL.md", "README.md"):
            content = (SKILL_DIR / doc_name).read_text(encoding="utf-8")
            self.assertNotIn("colab-collection", content, f"Stale repo name in {doc_name}")
            self.assertNotIn(
                "If `.venv` is missing, run `uv sync`",
                content,
                f"Stale 'uv sync' setup instruction in {doc_name}",
            )
            for block in _CODE_BLOCK_RE.findall(content):
                self.assertNotIn(
                    "uv run colab",
                    block,
                    f"Hardcoded 'uv run colab' found in code block of {doc_name}",
                )
                self.assertNotIn(
                    "uv sync",
                    block,
                    f"Stale 'uv sync' command found in code block of {doc_name}",
                )

    def test_readme_install_command_points_to_agents_repo(self) -> None:
        readme = (SKILL_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("npx skills add https://github.com/felipepenha/agents --skill colab-cli", readme)

    def test_all_relative_markdown_links_resolve(self) -> None:
        for doc_name in ("SKILL.md", "README.md"):
            doc_path = SKILL_DIR / doc_name
            content = doc_path.read_text(encoding="utf-8")
            for target in _MD_LINK_RE.findall(content):
                if target.startswith(("http://", "https://", "#")):
                    continue
                clean_target = target.split("#", 1)[0]
                if not clean_target:
                    continue
                resolved = (doc_path.parent / clean_target).resolve()
                self.assertTrue(
                    resolved.exists(),
                    f"Broken link {target!r} in {doc_name} -> {resolved}",
                )

    def test_safety_rules_documented_in_skill(self) -> None:
        skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        for token in (
            "colab auth",
            "colab repl",
            "colab drivemount",
            "colab edit",
            "bare `colab ssh`",
            "colab stop -s <name>",
            "CLI-only",
            "WebSocket upgrades are not allowed",
            f"uvx --from {colab_helper.COLAB_CLI_PACKAGE} colab",
        ):
            self.assertIn(token, skill, f"Missing required guidance {token!r} in SKILL.md")

    def test_resource_alternatives_and_freshness_check_documented(self) -> None:
        required_options = (
            "CPU — Standard",
            "CPU — High-RAM",
            "NVIDIA T4 — Standard",
            "NVIDIA T4 — High-RAM",
            "NVIDIA L4",
            "NVIDIA A100 (40 GB)",
            "NVIDIA A100 (80 GB)",
            "TPU v5e-1",
            "TPU v6e-1",
            "NVIDIA G4 (RTX PRO 6000)",
            "NVIDIA H100",
            "Included on Google AI Pro",
            "Pro+ / Ultra Only",
            "colab new --help",
            "colab update",
        )
        for doc_name in ("SKILL.md", "README.md"):
            content = (SKILL_DIR / doc_name).read_text(encoding="utf-8")
            for token in required_options:
                self.assertIn(token, content, f"Missing resource option/guidance {token!r} in {doc_name}")

        skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        for cli_flag in (
            "`--high-mem`",
            "`--gpu T4`",
            "`--gpu T4 --high-mem`",
            "`--gpu L4`",
            "`--gpu A100`",
            "`--gpu A100 --high-mem`",
            "`--tpu V5E1`",
            "`--tpu V6E1`",
            "`--gpu G4`",
            "`--gpu H100`",
        ):
            self.assertIn(cli_flag, skill, f"Missing CLI flag {cli_flag!r} in SKILL.md")

    def test_batch_job_monitoring_documented(self) -> None:
        skill = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        for token in (
            "## 5. Batch Job Monitoring (% Complete)",
            "Mandatory automatic monitor",
            "--timeout 0",
            "PYTHONUNBUFFERED=1",
            "--total <N>",
            "--structured-only",
            "[PROGRESS]",
            "colab_helper.py monitor",
            "colab_helper.py progress",
            "set -o pipefail",
            "DurationSeconds=10",
            "poll with a second `colab exec`",
        ):
            self.assertIn(token, skill, f"Missing batch monitoring guidance {token!r} in SKILL.md")

        readme = (SKILL_DIR / "README.md").read_text(encoding="utf-8")
        self.assertIn("percentage complete", readme)
        self.assertIn("colab_helper.py monitor", readme)

    def test_bundled_example_config_pyproject_and_main(self) -> None:
        example_dir = SKILL_DIR / "example"
        config_path = example_dir / "colab.toml"
        pyproject_path = example_dir / "pyproject.toml"
        main_path = example_dir / "main.py"

        cfg = colab_helper.load_and_validate_config(config_path)
        self.assertEqual(cfg["session"]["name"], "colab-example-cpu")
        self.assertEqual(cfg["session"]["lifecycle"], "persistent")
        self.assertEqual(cfg["resource"]["type"], "cpu")
        self.assertEqual(cfg["resource_flags"], [])

        plan = colab_helper.build_execution_plan(
            config=cfg,
            project_dir=example_dir,
            colab_cmd=["colab"],
            config_dir=example_dir,
        )
        actions = [step["action"] for step in plan["steps"]]
        self.assertEqual(
            actions,
            ["new", "archive", "upload", "extract", "rm", "install", "exec"],
        )
        self.assertFalse(plan["stop_on_exit"])

        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        deps = pyproject["project"]["dependencies"]
        self.assertTrue(any(d.startswith("humanize") for d in deps))

        source = main_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(main_path))

        fake_humanize = types.ModuleType("humanize")
        fake_humanize.naturalsize = lambda n: f"{n} bytes"

        old_humanize = sys.modules.get("humanize")
        old_main = sys.modules.get("main")
        sys.modules["humanize"] = fake_humanize
        sys.modules.pop("main", None)
        sys.path.insert(0, str(example_dir))
        try:
            import main as example_main  # type: ignore[import-not-found]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                example_main.main()
        finally:
            if sys.path and sys.path[0] == str(example_dir):
                sys.path.pop(0)
            sys.modules.pop("main", None)
            if old_main is not None:
                sys.modules["main"] = old_main
            if old_humanize is None:
                sys.modules.pop("humanize", None)
            else:
                sys.modules["humanize"] = old_humanize

        output = buf.getvalue()
        self.assertIn("Hello from Google Colab!", output)
        self.assertIn("bytes", output)


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for scripts/colab_helper.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_helper  # noqa: E402


def _make_stub(bin_dir: Path, name: str, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


class ResolveColabCmdTests(unittest.TestCase):
    def test_global_colab_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            _make_stub(bin_dir, "colab")
            _make_stub(bin_dir, "uv")
            _make_stub(bin_dir, "uvx")
            _make_stub(root / ".venv" / "bin", "colab")

            cmd, source = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(cmd, ["colab"])
            self.assertEqual(source, "path")

    def test_project_venv_with_and_without_uv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            venv_colab = _make_stub(root / ".venv" / "bin", "colab")

            cmd_no_uv, src_no_uv = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(cmd_no_uv, [str(venv_colab.resolve())])
            self.assertEqual(src_no_uv, "project-venv")

            _make_stub(bin_dir, "uv")
            cmd_uv, src_uv = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(cmd_uv, ["uv", "run", "colab"])
            self.assertEqual(src_uv, "project-venv-uv")

    def test_pyproject_declares_colab_variants(self) -> None:
        variants = [
            '[project]\nname = "a"\nversion = "0.1"\ndependencies = ["google-colab-cli>=0.1"]\n',
            (
                '[project]\nname = "a"\nversion = "0.1"\n'
                '[project.optional-dependencies]\ncolab = ["google_colab_cli"]\n'
            ),
            '[dependency-groups]\ndev = [{include-group = "lint"}, "Google.Colab.CLI[extra]"]\n',
            '[tool.uv]\ndev-dependencies = ["google-colab-cli"]\n',
        ]
        for toml_text in variants:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "pyproject.toml").write_text(toml_text, encoding="utf-8")
                bin_dir = root / "bin"
                _make_stub(bin_dir, "uv")
                _make_stub(bin_dir, "uvx")

                cmd, source = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
                self.assertEqual(cmd, ["uv", "run", "colab"])
                self.assertEqual(source, "project-pyproject-uv")

    def test_pyproject_without_colab_falls_back_to_uvx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "app"\nversion = "0.1"\ndependencies = ["numpy"]\n',
                encoding="utf-8",
            )
            bin_dir = root / "bin"
            _make_stub(bin_dir, "uv")
            _make_stub(bin_dir, "uvx")

            cmd, source = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(cmd, ["uvx", "--from", colab_helper.COLAB_CLI_PACKAGE, "colab"])
            self.assertEqual(source, "uvx")

    def test_non_python_repo_uses_uvx_then_uv_tool_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            _make_stub(bin_dir, "uvx")

            cmd_uvx, src_uvx = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(cmd_uvx, ["uvx", "--from", colab_helper.COLAB_CLI_PACKAGE, "colab"])
            self.assertEqual(src_uvx, "uvx")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            _make_stub(bin_dir, "uv")

            cmd_uv, src_uv = colab_helper.resolve_colab_cmd(cwd=root, env_path=str(bin_dir))
            self.assertEqual(
                cmd_uv,
                ["uv", "tool", "run", "--from", colab_helper.COLAB_CLI_PACKAGE, "colab"],
            )
            self.assertEqual(src_uv, "uv-tool-run")

    def test_missing_cli_and_uv_raises_and_cli_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(colab_helper.ColabCLINotFoundError):
                colab_helper.resolve_colab_cmd(cwd=root, env_path=str(root / "empty-bin"))

            stderr_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"PATH": str(root / "empty-bin")}, clear=True),
                mock.patch("sys.stderr", stderr_buf),
            ):
                rc = colab_helper.main(["resolve", "--cwd", str(root)])
            self.assertEqual(rc, 1)
            expected_msg = f"uv tool install {colab_helper.COLAB_CLI_PACKAGE}"
            self.assertIn(expected_msg, stderr_buf.getvalue())

    def test_resolve_cli_json_output_in_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            _make_stub(bin_dir, "colab")
            stdout_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"PATH": str(bin_dir)}, clear=True),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = colab_helper.main(["resolve", "--cwd", str(root), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload, {"cmd": ["colab"], "source": "path"})


class ConfigDiscoveryAndPlanTests(unittest.TestCase):
    def test_discover_direct_nested_pruned_and_ancestor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".git").mkdir()

            direct = repo / "proj_a"
            direct.mkdir()
            (direct / "colab.toml").write_text("[session]\nname='a'\n", encoding="utf-8")
            (direct / ".venv").mkdir()
            (direct / ".venv" / "colab.toml").write_text(
                "[session]\nname='ignored'\n", encoding="utf-8"
            )
            (direct / ".git").mkdir()
            (direct / ".git" / "colab.toml").write_text(
                "[session]\nname='ignored'\n", encoding="utf-8"
            )

            res_direct = colab_helper.discover_colab_toml(direct)
            self.assertEqual(res_direct["status"], "found")
            self.assertEqual(res_direct["config_path"], str((direct / "colab.toml").resolve()))
            self.assertEqual(res_direct["project_dir"], str(direct.resolve()))

            nested = repo / "proj_b"
            (nested / "config").mkdir(parents=True)
            (nested / "pyproject.toml").write_text(
                '[project]\nname="b"\nversion="0.1"\n', encoding="utf-8"
            )
            (nested / "config" / "colab.toml").write_text("[session]\nname='b'\n", encoding="utf-8")
            res_nested = colab_helper.discover_colab_toml(nested)
            self.assertEqual(res_nested["status"], "found")
            self.assertEqual(res_nested["project_dir"], str(nested.resolve()))

            sub = nested / "src" / "pkg"
            sub.mkdir(parents=True)
            (nested / "colab.toml").write_text("[session]\nname='root-b'\n", encoding="utf-8")
            res_anc = colab_helper.discover_colab_toml(sub)
            self.assertEqual(res_anc["status"], "found")
            self.assertEqual(res_anc["config_path"], str((nested / "colab.toml").resolve()))

    def test_discover_does_not_escape_git_root_and_detects_multiple_or_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outer = Path(tmp)
            (outer / "colab.toml").write_text("[session]\nname='outside'\n", encoding="utf-8")
            repo = outer / "repo"
            (repo / ".git").mkdir(parents=True)
            sub = repo / "sub"
            sub.mkdir()

            res_missing = colab_helper.discover_colab_toml(sub)
            self.assertEqual(res_missing["status"], "missing")

            (sub / "a").mkdir()
            (sub / "b").mkdir()
            (sub / "a" / "colab.toml").write_text("[session]\nname='1'\n", encoding="utf-8")
            (sub / "b" / "colab.toml").write_text("[session]\nname='2'\n", encoding="utf-8")
            res_multi = colab_helper.discover_colab_toml(sub)
            self.assertEqual(res_multi["status"], "multiple")
            self.assertEqual(len(res_multi["matches"]), 2)

    def test_validation_and_single_shape_high_mem_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "colab.toml"

            cfg_path.write_text(
                '[session]\nname="g"\n[resource]\ntype="gpu"\naccelerator="a100"\nhigh_mem=true\n',
                encoding="utf-8",
            )
            ok_gpu = colab_helper.load_and_validate_config(cfg_path)
            self.assertEqual(ok_gpu["resource_flags"], ["--gpu", "A100", "--high-mem"])
            self.assertEqual(ok_gpu["warnings"], [])

            for acc_type, acc in (("gpu", "L4"), ("tpu", "V5E1"), ("tpu", "V6E1")):
                cfg_path.write_text(
                    f'[resource]\ntype="{acc_type}"\naccelerator="{acc}"\nhigh_mem=true\n',
                    encoding="utf-8",
                )
                cfg = colab_helper.load_and_validate_config(cfg_path)
                flag = "--gpu" if acc_type == "gpu" else "--tpu"
                self.assertEqual(cfg["resource_flags"], [flag, acc])
                self.assertEqual(len(cfg["warnings"]), 1)

            invalid_cases = [
                '[resource]\ntype="gpu"\n',
                '[resource]\ntype="tpu"\n',
                '[resource]\ntype="gpu"\naccelerator="RTX4090"\n',
                '[resource]\ntype="cpu"\naccelerator="T4"\n',
                '[resource]\ntype="fpga"\n',
                '[session]\nlifecycle="forever"\n',
            ]
            for bad_toml in invalid_cases:
                cfg_path.write_text(bad_toml, encoding="utf-8")
                with self.assertRaises(colab_helper.ConfigValidationError):
                    colab_helper.load_and_validate_config(cfg_path)

    def test_execution_plans_for_ephemeral_and_ipynb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            cfg_path = proj / "colab.toml"
            (proj / "train.py").write_text("print(1)\n", encoding="utf-8")
            (proj / "nb.ipynb").write_text("{}\n", encoding="utf-8")

            # 1. Simple ephemeral .py -> colab run
            cfg_path.write_text(
                '[session]\nname="e1"\nlifecycle="ephemeral"\n'
                '[resource]\ntype="gpu"\naccelerator="T4"\n'
                '[run]\nentrypoint="train.py"\n',
                encoding="utf-8",
            )
            plan1 = colab_helper.build_execution_plan(
                colab_helper.load_and_validate_config(cfg_path),
                proj,
                ["uvx", "--from", colab_helper.COLAB_CLI_PACKAGE, "colab"],
            )
            self.assertEqual(plan1["mode"], "ephemeral-run")
            self.assertEqual([s["action"] for s in plan1["steps"]], ["run"])
            self.assertFalse(plan1["stop_on_exit"])

            # 2. Ephemeral + sync_dir -> managed (extract + separate rm) + stop
            cfg_path.write_text(
                '[session]\nname="e2"\nlifecycle="ephemeral"\n'
                '[run]\nentrypoint="train.py"\nsync_dir=true\nremote_dir="/content/my app"\n',
                encoding="utf-8",
            )
            plan2 = colab_helper.build_execution_plan(
                colab_helper.load_and_validate_config(cfg_path),
                proj,
                ["colab"],
            )
            self.assertEqual(plan2["mode"], "ephemeral-managed")
            self.assertEqual(
                [s["action"] for s in plan2["steps"]],
                ["new", "archive", "upload", "extract", "rm", "exec", "stop"],
            )
            self.assertTrue(plan2["stop_on_exit"])
            self.assertIn("'/content/my app'", plan2["steps"][3]["stdin"])
            self.assertNotIn("rm -f", plan2["steps"][3]["stdin"])

            # 3. Ephemeral + install_pyproject with pyproject.toml -> managed + stop
            (proj / "pyproject.toml").write_text(
                '[project]\nname="x"\nversion="0.1"\n', encoding="utf-8"
            )
            cfg_path.write_text(
                '[session]\nname="e3"\nlifecycle="ephemeral"\n'
                '[run]\nentrypoint="train.py"\ninstall_pyproject=true\n',
                encoding="utf-8",
            )
            plan3 = colab_helper.build_execution_plan(
                colab_helper.load_and_validate_config(cfg_path),
                proj,
                ["colab"],
            )
            expected_actions = ["new", "install", "exec", "stop"]
            self.assertEqual([s["action"] for s in plan3["steps"]], expected_actions)

            # 4. Ephemeral + sync_dir + .ipynb -> exec -f + stop
            cfg_path.write_text(
                '[session]\nname="e4"\nlifecycle="ephemeral"\n'
                '[run]\nentrypoint="nb.ipynb"\nsync_dir=true\n',
                encoding="utf-8",
            )
            plan4 = colab_helper.build_execution_plan(
                colab_helper.load_and_validate_config(cfg_path),
                proj,
                ["colab"],
            )
            exec_step = [s for s in plan4["steps"] if s["action"] == "exec"][0]
            self.assertIn("-f", exec_step["cmd"])
            self.assertEqual(plan4["steps"][-1]["action"], "stop")

    def test_build_sync_archive_excludes_vcs_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "project"
            (proj / "pkg").mkdir(parents=True)
            (proj / "main.py").write_text("print('ok')\n", encoding="utf-8")
            (proj / "pkg" / "util.py").write_text("x = 1\n", encoding="utf-8")
            (proj / ".venv").mkdir()
            (proj / ".venv" / "skip.py").write_text("skip\n", encoding="utf-8")
            (proj / ".git").mkdir()
            (proj / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (proj / "__pycache__").mkdir()
            (proj / "__pycache__" / "a.pyc").write_bytes(b"0")
            (proj / ".pytest_cache").mkdir()
            (proj / ".pytest_cache" / "CACHEDIR.TAG").write_text("tag\n", encoding="utf-8")
            (proj / "stray.pyc").write_bytes(b"0")

            archive = root / "out" / "sync.tar.gz"
            colab_helper.build_sync_archive(proj, archive)
            self.assertTrue(archive.is_file())

            with tarfile.open(archive, "r:gz") as tf:
                names = {
                    m.name.lstrip("./")
                    for m in tf.getmembers()
                    if m.name not in {".", "./"}
                }

            self.assertIn("main.py", names)
            self.assertIn("pkg/util.py", names)
            for forbidden in (".venv", ".git", "__pycache__", ".pytest_cache", "stray.pyc"):
                self.assertFalse(
                    any(forbidden in n for n in names),
                    f"Excluded entry {forbidden!r} leaked into archive: {sorted(names)}",
                )

    def test_plan_cli_subcommand_outputs_json_in_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            _make_stub(bin_dir, "colab")
            stdout_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"PATH": str(bin_dir)}, clear=True),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = colab_helper.main(["plan", str(SKILL_DIR / "example")])
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["discovery"]["status"], "found")
            self.assertEqual(payload["cli"]["cmd"], ["colab"])
            self.assertEqual(payload["plan"]["mode"], "persistent")


if __name__ == "__main__":
    unittest.main()

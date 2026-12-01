"""Offline unit tests for scripts/colab_helper.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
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
            '[project]\nname = "a"\nversion = "0.1"\n[project.optional-dependencies]\ncolab = ["google_colab_cli"]\n',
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
            self.assertIn(f"uv tool install {colab_helper.COLAB_CLI_PACKAGE}", stderr_buf.getvalue())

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
            (direct / ".venv" / "colab.toml").write_text("[session]\nname='ignored'\n", encoding="utf-8")
            (direct / ".git").mkdir()
            (direct / ".git" / "colab.toml").write_text("[session]\nname='ignored'\n", encoding="utf-8")

            res_direct = colab_helper.discover_colab_toml(direct)
            self.assertEqual(res_direct["status"], "found")
            self.assertEqual(res_direct["config_path"], str((direct / "colab.toml").resolve()))
            self.assertEqual(res_direct["project_dir"], str(direct.resolve()))

            nested = repo / "proj_b"
            (nested / "config").mkdir(parents=True)
            (nested / "pyproject.toml").write_text('[project]\nname="b"\nversion="0.1"\n', encoding="utf-8")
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
            (proj / "pyproject.toml").write_text('[project]\nname="x"\nversion="0.1"\n', encoding="utf-8")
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
            self.assertEqual([s["action"] for s in plan3["steps"]], ["new", "install", "exec", "stop"])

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


class ProgressParsingTests(unittest.TestCase):
    def test_parse_structured_tqdm_counter_percent_and_empty(self) -> None:
        # 1. Structured [PROGRESS] line (newest wins over older lines)
        structured = (
            "[PROGRESS] 10.0% (20/200) | elapsed=00m10s\n"
            "some regular log output\n"
            "[PROGRESS] 42.5% (85/200) | elapsed=01m02s | eta=01m24s\n"
        )
        snap = colab_helper.parse_progress_text(structured, width=10)
        self.assertTrue(snap["found"])
        self.assertEqual(snap["percent"], 42.5)
        self.assertEqual(snap["completed"], 85)
        self.assertEqual(snap["total"], 200)
        self.assertEqual(snap["source"], "structured")
        self.assertEqual(snap["bar"], "[████░░░░░░]")
        self.assertEqual(
            colab_helper.format_progress_summary(snap),
            "[████░░░░░░] 42.5% (85/200)",
        )

        # 2. tqdm carriage-return updates with ANSI codes
        tqdm_log = (
            "\x1b[32m 20%|██        | 40/200 [00:20<01:20]\r"
            " 75%|███████▌  | 150/200 [01:15<00:25, 2.00it/s]\x1b[0m"
        )
        snap_tqdm = colab_helper.parse_progress_text(tqdm_log, width=10)
        self.assertTrue(snap_tqdm["found"])
        self.assertEqual(snap_tqdm["percent"], 75.0)
        self.assertEqual(snap_tqdm["completed"], 150)
        self.assertEqual(snap_tqdm["total"], 200)
        self.assertEqual(snap_tqdm["source"], "tqdm")

        # 3. Labeled counter (Epoch / Step)
        counter_log = "Starting training...\nEpoch 3/10 loss=0.41\n"
        snap_cnt = colab_helper.parse_progress_text(counter_log, width=10)
        self.assertTrue(snap_cnt["found"])
        self.assertEqual(snap_cnt["percent"], 30.0)
        self.assertEqual(snap_cnt["completed"], 3)
        self.assertEqual(snap_cnt["total"], 10)
        self.assertEqual(snap_cnt["source"], "counter")

        # 4. Generic percentage only
        pct_log = "Indexing dataset: 88.5% complete\n"
        snap_pct = colab_helper.parse_progress_text(pct_log, width=10)
        self.assertTrue(snap_pct["found"])
        self.assertEqual(snap_pct["percent"], 88.5)
        self.assertIsNone(snap_pct["completed"])
        self.assertEqual(snap_pct["source"], "percent")
        self.assertEqual(colab_helper.format_progress_summary(snap_pct), "[█████████░] 88.5%")

        # 5. Indeterminate / no progress found
        snap_none = colab_helper.parse_progress_text("Warming up CUDA kernels...\n", width=10)
        self.assertFalse(snap_none["found"])
        self.assertIsNone(snap_none["percent"])
        self.assertIn("N/A", colab_helper.format_progress_summary(snap_none))

    def test_progress_cli_subcommand_file_json_stdin_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "batch.log"
            log_path.write_text("[PROGRESS] 60.0% (120/200)\n", encoding="utf-8")

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = colab_helper.main(["progress", str(log_path), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["percent"], 60.0)
            self.assertEqual(payload["completed"], 120)
            self.assertEqual(payload["total"], 200)

            stdout_text = io.StringIO()
            with (
                mock.patch("sys.stdin", io.StringIO("Step 50/100\n")),
                contextlib.redirect_stdout(stdout_text),
            ):
                rc_stdin = colab_helper.main(["progress", "-", "--width", "10"])
            self.assertEqual(rc_stdin, 0)
            self.assertEqual(stdout_text.getvalue().strip(), "[█████░░░░░] 50.0% (50/100)")

            stderr_buf = io.StringIO()
            with mock.patch("sys.stderr", stderr_buf):
                rc_missing = colab_helper.main(["progress", str(Path(tmp) / "nope.log")])
            self.assertEqual(rc_missing, 1)
            self.assertIn("Log file not found", stderr_buf.getvalue())

    def test_duration_eta_and_live_monitor_line_formatting(self) -> None:
        self.assertEqual(colab_helper.format_duration(65), "01m 05s")
        self.assertEqual(colab_helper.format_duration(3665), "1h 01m 05s")
        self.assertIsNone(colab_helper.estimate_eta_seconds(None, 10.0))
        self.assertIsNone(colab_helper.estimate_eta_seconds(0.0, 10.0))
        self.assertEqual(colab_helper.estimate_eta_seconds(100.0, 42.0), 0.0)
        self.assertAlmostEqual(colab_helper.estimate_eta_seconds(25.0, 10.0) or 0.0, 30.0)

        snap = colab_helper.parse_progress_text("[PROGRESS] 50.0% (50/100)\n", width=10)
        line = colab_helper.format_live_monitor_line(
            snap, elapsed=60.0, label="job-t4 · T4", done=False
        )
        self.assertEqual(
            line,
            "[job-t4 · T4] [█████░░░░░] 50.0% (50/100) | Elapsed: 01m 00s | ETA: ~01m 00s",
        )

    def test_monitor_stream_mirrors_log_and_supports_tty_and_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mirror_log = Path(tmp) / "mirror.log"
            raw_input = (
                "Booting runtime...\n"
                " 25%|██▌       | 25/100 [00:10<00:30]\r"
                "100%|██████████| 100/100 [00:40<00:00]\n"
            )
            out_lines = io.StringIO()
            now = [0.0]

            def fake_clock() -> float:
                now[0] += 5.0
                return now[0]

            snap = colab_helper.monitor_stream(
                io.StringIO(raw_input),
                out_lines,
                width=10,
                label="s1 · T4",
                log_path=mirror_log,
                interval=0.1,
                mode="lines",
                clock=fake_clock,
            )
            self.assertEqual(snap["percent"], 100.0)
            with mirror_log.open("r", encoding="utf-8", newline="") as fh:
                self.assertEqual(fh.read(), raw_input)
            rendered = out_lines.getvalue()
            self.assertIn("[s1 · T4] [██████████] 100.0% (100/100)", rendered)
            self.assertIn("| Done", rendered)

            out_tty = io.StringIO()
            colab_helper.monitor_stream(
                io.StringIO("[PROGRESS] 40.0% (4/10)\n[PROGRESS] 100.0% (10/10)\n"),
                out_tty,
                width=10,
                interval=0.05,
                mode="tty",
                clock=fake_clock,
            )
            self.assertIn("\r\x1b[2K", out_tty.getvalue())
            self.assertTrue(out_tty.getvalue().endswith("\n"))

    def test_monitor_stream_live_os_pipe_handles_cr_chunks(self) -> None:
        r_fd, w_fd = os.pipe()
        out = io.StringIO()
        try:
            os.write(w_fd, b"[PROGRESS] 30.0% (3/10)\r[PROGRESS] 100.0% (10/10)\n")
            os.close(w_fd)
            w_fd = -1
            with os.fdopen(r_fd, "r", encoding="utf-8") as reader:
                r_fd = -1
                snap = colab_helper.monitor_stream(
                    reader, out, width=10, interval=0.05, mode="lines"
                )
        finally:
            if w_fd >= 0:
                os.close(w_fd)
            if r_fd >= 0:
                os.close(r_fd)
        self.assertEqual(snap["percent"], 100.0)
        self.assertIn("100.0% (10/10)", out.getvalue())
        self.assertIn("| Done", out.getvalue())

    def test_monitor_log_file_tails_until_100_and_done_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "batch.log"
            out = io.StringIO()
            step = [0]
            clock_val = [0.0]

            def fake_clock() -> float:
                return clock_val[0]

            def fake_sleep(dt: float) -> None:
                clock_val[0] += dt
                step[0] += 1
                if step[0] == 1:
                    log_path.write_text("[PROGRESS] 25.0% (25/100)\n", encoding="utf-8")
                elif step[0] == 2:
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write("[PROGRESS] 100.0% (100/100)\n")

            snap = colab_helper.monitor_log_file(
                log_path,
                out,
                width=10,
                label="tail-test",
                interval=1.0,
                mode="lines",
                stop_at_100=True,
                clock=fake_clock,
                sleeper=fake_sleep,
            )
            self.assertEqual(snap["percent"], 100.0)
            text = out.getvalue()
            self.assertIn("25.0% (25/100)", text)
            self.assertIn("100.0% (100/100)", text)
            self.assertIn("| Done", text)

            # Done-file termination even when percentage never hits 100%
            log_done = root / "indeterminate.log"
            done_sentinel = root / "batch.done"
            log_done.write_text("Epoch 2/5\n", encoding="utf-8")
            done_step = [0]
            out_done = io.StringIO()

            def fake_sleep_done(dt: float) -> None:
                clock_val[0] += dt
                done_step[0] += 1
                if done_step[0] == 1:
                    done_sentinel.write_text("ok\n", encoding="utf-8")

            snap_done = colab_helper.monitor_log_file(
                log_done,
                out_done,
                width=10,
                interval=0.5,
                mode="lines",
                done_file=done_sentinel,
                clock=fake_clock,
                sleeper=fake_sleep_done,
            )
            self.assertEqual(snap_done["percent"], 40.0)
            self.assertIn("| Done", out_done.getvalue())

    def test_monitor_cli_subcommand_in_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "done.log"
            log_path.write_text("[PROGRESS] 100.0% (10/10)\n", encoding="utf-8")
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = colab_helper.main(
                    ["monitor", str(log_path), "--label", "cli-test", "--stop-at-100", "--mode", "lines"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("[cli-test]", stdout_buf.getvalue())
            self.assertIn("100.0% (10/10)", stdout_buf.getvalue())
            self.assertIn("| Done", stdout_buf.getvalue())

    def test_warmup_bars_and_expected_total_prevent_false_100_percent(self) -> None:
        warmup_log = (
            "Fetching 4 files: 100%|██████████| 4/4 [00:05<00:00]\n"
            "Loading safetensors checkpoint shards: 100% Completed | 3/3 [00:02<00:00, 1.29it/s]\n"
            "Capturing CUDA graphs: 100%|██████████| 35/35 [00:08<00:00]\n"
        )
        # Without expected_total: warmup bars are ignored for % and tracked as Stage
        snap_no_total = colab_helper.parse_progress_text(warmup_log, width=10)
        self.assertFalse(snap_no_total["found"])
        self.assertIsNone(snap_no_total["percent"])
        self.assertEqual(snap_no_total["stage"], "Capturing CUDA graphs")

        # With expected_total=500: starts cleanly at 0.0% (0/500) with Stage
        snap_with_total = colab_helper.parse_progress_text(
            warmup_log, width=10, expected_total=500
        )
        self.assertFalse(snap_with_total["found"])
        self.assertEqual(snap_with_total["percent"], 0.0)
        self.assertEqual(snap_with_total["completed"], 0)
        self.assertEqual(snap_with_total["total"], 500)
        self.assertEqual(snap_with_total["stage"], "Capturing CUDA graphs")
        self.assertIn("0.0% (0/500) | Stage: Capturing CUDA graphs", colab_helper.format_progress_summary(snap_with_total))

        # Mismatched non-warmup denominator (e.g., 35/35) is ignored when total=500;
        # matching 100/500 advances progress cleanly.
        mixed_log = (
            warmup_log
            + "Some helper loop: 100%|██████████| 35/35 [00:01<00:00]\n"
            + "Processed prompts:  20%|██        | 100/500 [00:40<02:40]\n"
        )
        snap_mixed = colab_helper.parse_progress_text(mixed_log, width=10, expected_total=500)
        self.assertTrue(snap_mixed["found"])
        self.assertEqual(snap_mixed["percent"], 20.0)
        self.assertEqual(snap_mixed["completed"], 100)
        self.assertEqual(snap_mixed["total"], 500)

        # structured_only ignores tqdm entirely and reads [PROGRESS] + stage=
        snap_struct_none = colab_helper.parse_progress_text(
            mixed_log, width=10, expected_total=500, structured_only=True
        )
        self.assertFalse(snap_struct_none["found"])
        self.assertEqual(snap_struct_none["percent"], 0.0)

        snap_struct_ok = colab_helper.parse_progress_text(
            mixed_log + "[PROGRESS] 50.0% (250/500) | stage=decoding\n",
            width=10,
            expected_total=500,
            structured_only=True,
        )
        self.assertTrue(snap_struct_ok["found"])
        self.assertEqual(snap_struct_ok["percent"], 50.0)
        self.assertEqual(snap_struct_ok["stage"], "decoding")

        # monitor_stream with --total does not falsely report 100% during safetensors load
        out = io.StringIO()
        now = [0.0]

        def fake_clock() -> float:
            now[0] += 5.0
            return now[0]

        snap_stream = colab_helper.monitor_stream(
            io.StringIO(warmup_log + "Processed prompts: 10%|█         | 50/500 [00:10<01:30]\n"),
            out,
            width=10,
            label="a100",
            interval=0.1,
            mode="lines",
            expected_total=500,
            clock=fake_clock,
        )
        self.assertEqual(snap_stream["percent"], 10.0)
        self.assertNotIn("100.0%", out.getvalue())
        self.assertIn("10.0% (50/500)", out.getvalue())


if __name__ == "__main__":
    unittest.main()

"""Offline CLI contract tests against the locally available `google-colab-cli`.

Never connects to Google Colab servers, never initiates OAuth/ADC flows, and
never hits PyPI (`uvx --offline` only). Skips cleanly if `google-colab-cli` is
not installed or cached locally.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ALLOWED_ENV_KEYS = ("PATH", "HOME", "USER", "TMPDIR", "UV_CACHE_DIR", "UV_TOOL_DIR")


def _clean_env() -> dict[str, str]:
    env: dict[str, str] = {"NO_COLOR": "1", "COLUMNS": "120", "TERM": "dumb"}
    for key in _ALLOWED_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _find_offline_colab_cmd() -> list[str]:
    if shutil.which("colab"):
        probe = subprocess.run(
            ["colab", "--help"],
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return ["colab"]

    if shutil.which("uvx"):
        cmd = ["uvx", "--offline", "--from", "google-colab-cli", "colab"]
        probe = subprocess.run(
            [*cmd, "--help"],
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return cmd

    raise unittest.SkipTest(
        "google-colab-cli is neither on PATH nor cached for 'uvx --offline'"
    )


class OfflineCLIContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.colab_cmd = _find_offline_colab_cmd()

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*self.colab_cmd, *args],
            env=_clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )

    @staticmethod
    def _strip(text: str) -> str:
        return _ANSI_RE.sub("", text)

    def test_top_level_help_flags(self) -> None:
        res = self._run_cli("--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        out = self._strip(res.stdout)
        for flag in (
            "--client-oauth-config",
            "--config",
            "--logtostderr",
            "--auth",
            "oauth2",
        ):
            self.assertIn(flag, out)

    def test_documented_subcommands_and_flags_exist(self) -> None:
        expected_flags: dict[str, tuple[str, ...]] = {
            "sessions": (),
            "status": ("--session",),
            "usage": (),
            "new": ("--session", "--gpu", "--tpu", "--high-mem"),
            "run": ("--session", "--gpu", "--tpu", "--high-mem", "--keep", "--timeout", "--env"),
            "exec": ("--session", "--file", "--output-image", "--timeout", "--env"),
            "install": ("--session", "--requirement"),
            "upload": ("--session",),
            "download": ("--session",),
            "ls": ("--session",),
            "rm": ("--session",),
            "log": ("--session", "--lines", "--type", "--output"),
            "ssh": (
                "--session",
                "--proxy-mode",
                "--identity",
                "--gpu",
                "--tpu",
                "--high-mem",
                "--rm",
            ),
            "url": ("--session", "--open"),
            "restart-kernel": ("--session",),
            "stop": ("--session",),
        }
        for subcmd, flags in expected_flags.items():
            with self.subTest(subcommand=subcmd):
                res = self._run_cli(subcmd, "--help")
                self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
                out = self._strip(res.stdout)
                for flag in flags:
                    self.assertIn(flag, out, f"{flag} missing from '{subcmd} --help'")

    def test_run_nonexistent_script_fails_locally_without_server_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "sessions.json"
            missing = Path(tmp) / "does_not_exist.py"
            res = self._run_cli("--config", str(cfg), "run", str(missing))
            self.assertNotEqual(res.returncode, 0)
            combined = self._strip(res.stdout + res.stderr)
            self.assertIn("Script not found", combined)


if __name__ == "__main__":
    unittest.main()

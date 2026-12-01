"""Offline CLI contract tests against the locally available `google-colab-cli`.

Never connects to Google Colab servers, never initiates OAuth/ADC flows, and
never hits PyPI (`uvx --offline` only). Skips cleanly if `google-colab-cli` is
not installed or cached locally.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILL_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_helper  # noqa: E402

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
            "ssh": ("--session", "--proxy-mode", "--identity", "--gpu", "--tpu", "--high-mem", "--rm"),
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

    def test_new_help_accelerators_match_helper_catalog(self) -> None:
        res = self._run_cli("new", "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        # Strip ANSI escapes, box borders, and collapse whitespace so wrapped
        # `Supported: ...` lists parse reliably across terminal widths.
        cleaned = re.sub(r"[│╭╮╰╯─]", " ", self._strip(res.stdout))
        flat = re.sub(r"\s+", " ", cleaned)

        gpu_match = re.search(r"GPU accelerator variant\.\s*Supported:\s*([A-Z0-9,\s]+)\.", flat)
        tpu_match = re.search(r"TPU accelerator variant\.\s*Supported:\s*([A-Z0-9,\s]+)\.", flat)
        self.assertIsNotNone(gpu_match, f"Could not parse GPU list from: {flat}")
        self.assertIsNotNone(tpu_match, f"Could not parse TPU list from: {flat}")
        assert gpu_match is not None and tpu_match is not None

        cli_gpus = tuple(item.strip() for item in gpu_match.group(1).split(",") if item.strip())
        cli_tpus = tuple(item.strip() for item in tpu_match.group(1).split(",") if item.strip())
        self.assertEqual(cli_gpus, colab_helper.SUPPORTED_GPUS)
        self.assertEqual(cli_tpus, colab_helper.SUPPORTED_TPUS)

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

"""Smoke tests for the `phylodca` CLI: every subcommand's --help must exit 0."""

import subprocess
import sys

import pytest


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "utils.cli", *args],
        capture_output=True,
        text=True,
    )


def test_top_level_help():
    result = _run("--help")
    assert result.returncode == 0
    assert "usage" in result.stdout.lower()


@pytest.mark.parametrize("subcommand", ["asr", "sample", "run"])
def test_subcommand_help(subcommand):
    result = _run(subcommand, "--help")
    assert result.returncode == 0
    assert "usage" in result.stdout.lower()


def test_missing_command_errors():
    result = _run()
    assert result.returncode != 0


def test_missing_required_arg_errors():
    result = _run("asr")
    assert result.returncode != 0
    assert "required" in result.stderr.lower()

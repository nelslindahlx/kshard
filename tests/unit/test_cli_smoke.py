"""Unit smoke tests for the kshard CLI and package metadata."""

from __future__ import annotations

from typer.testing import CliRunner

from kshard import SPEC_VERSION, __version__
from kshard.cli import app


def test_version_and_cli_commands_registered() -> None:
    runner = CliRunner()
    version_res = runner.invoke(app, ["--version"])
    assert version_res.exit_code == 0
    assert __version__ in version_res.stdout
    assert SPEC_VERSION == "0.1.0"

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in (
        "extract",
        "build",
        "validate",
        "pack",
        "unpack",
        "inspect",
        "query",
        "compile-lora",
        "eval",
    ):
        assert cmd in help_res.stdout

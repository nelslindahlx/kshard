#!/usr/bin/env python3
"""Offline package & CLI smoke example."""

from __future__ import annotations

from typer.testing import CliRunner

import kshard
from kshard.cli import app


def main() -> int:
    runner = CliRunner()
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0
    print(f"[Example] kshard v{kshard.__version__} (spec {kshard.SPEC_VERSION}) ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

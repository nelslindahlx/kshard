#!/usr/bin/env python3
"""Cross-platform stratified local CI runner with per-stage timing summary."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COV_FAIL_UNDER = 90


def _run_step(label: str, cmd: list[str], timings: list[tuple[str, float, int]]) -> int:
    start = time.perf_counter()
    print(f"==> [{label}] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    elapsed = time.perf_counter() - start
    timings.append((label, elapsed, res.returncode))
    return res.returncode


def _stage_canary(py: str, timings: list[tuple[str, float, int]]) -> int:
    rc = _run_step("canary:import", [py, "-W", "error::Warning", "-c", "import kshard"], timings)
    if rc != 0:
        return rc
    return _run_step("canary:meta", [py, "-m", "pytest", "tests/meta/", "-q"], timings)


def _stage_skill(py: str, timings: list[tuple[str, float, int]]) -> int:
    return _run_step("skill:smoke", [py, "scripts/smoke_skill.py"], timings)


def _stage_lint(py: str, timings: list[tuple[str, float, int]]) -> int:
    targets = ["src", "tests", "benchmarks", "examples", "scripts"]
    rc = _run_step("lint:ruff-check", [py, "-m", "ruff", "check", *targets], timings)
    if rc != 0:
        return rc
    return _run_step("lint:ruff-format", [py, "-m", "ruff", "format", "--check", *targets], timings)


def _stage_typecheck(py: str, timings: list[tuple[str, float, int]]) -> int:
    return _run_step("typecheck:mypy", [py, "-m", "mypy", "--strict", "src"], timings)


def _stage_unit(py: str, timings: list[tuple[str, float, int]]) -> int:
    return _run_step("test:unit", [py, "-m", "pytest", "tests/unit/", "-q"], timings)


def _stage_test_cov(py: str, timings: list[tuple[str, float, int]]) -> int:
    rc = _run_step(
        "test:coverage",
        [
            py,
            "-m",
            "pytest",
            "--cov=kshard",
            "--cov-report=term-missing",
            f"--cov-fail-under={COV_FAIL_UNDER}",
        ],
        timings,
    )
    if rc != 0:
        return rc
    return _run_step(
        "test:cov-gate",
        [py, "-m", "coverage", "report", f"--fail-under={COV_FAIL_UNDER}"],
        timings,
    )


def _stage_golden(py: str, timings: list[tuple[str, float, int]]) -> int:
    rc = _run_step("golden:tests", [py, "-m", "pytest", "tests/golden/", "-q"], timings)
    if rc != 0:
        return rc
    for script in sorted((REPO_ROOT / "benchmarks").glob("*.py")):
        rc = _run_step(f"golden:{script.name}", [py, str(script.relative_to(REPO_ROOT))], timings)
        if rc != 0:
            return rc
    return 0


def _stage_examples(py: str, timings: list[tuple[str, float, int]]) -> int:
    for script in sorted((REPO_ROOT / "examples").glob("*.py")):
        rc = _run_step(f"examples:{script.name}", [py, str(script.relative_to(REPO_ROOT))], timings)
        if rc != 0:
            return rc
    return 0


def _print_summary(timings: list[tuple[str, float, int]], total_elapsed: float) -> None:
    print("\n--- Stratified Local CI Timings ---")
    for label, secs, rc in timings:
        status = "PASS" if rc == 0 else f"FAIL (exit {rc})"
        print(f"  {label:<28} {secs:>6.2f}s  [{status}]")
    print(f"  {'TOTAL':<28} {total_elapsed:>6.2f}s  (0 GitHub Actions minutes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard stratified local CI runner")
    parser.add_argument(
        "--stage",
        choices=[
            "canary",
            "skill",
            "lint",
            "typecheck",
            "smoke-pr",
            "test",
            "golden",
            "examples",
            "local-ci",
        ],
        default="local-ci",
        help="CI stage to execute",
    )
    args = parser.parse_args()

    py = sys.executable
    timings: list[tuple[str, float, int]] = []
    suite_start = time.perf_counter()

    stages_map = {
        "canary": [_stage_canary],
        "skill": [_stage_skill],
        "lint": [_stage_lint],
        "typecheck": [_stage_typecheck],
        "smoke-pr": [_stage_canary, _stage_skill, _stage_lint, _stage_typecheck, _stage_unit],
        "test": [_stage_test_cov],
        "golden": [_stage_golden],
        "examples": [_stage_examples],
        "local-ci": [
            _stage_canary,
            _stage_skill,
            _stage_lint,
            _stage_typecheck,
            _stage_test_cov,
            _stage_golden,
            _stage_examples,
        ],
    }

    final_rc = 0
    for fn in stages_map[args.stage]:
        final_rc = fn(py, timings)
        if final_rc != 0:
            break

    _print_summary(timings, time.perf_counter() - suite_start)
    return final_rc


if __name__ == "__main__":
    raise SystemExit(main())

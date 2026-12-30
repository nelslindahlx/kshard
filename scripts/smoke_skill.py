#!/usr/bin/env python3
"""Lightweight offline smoke test for the kshard package and agent skill manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

EXPECTED_VERSION = "0.2.0"
REPO_ROOT = Path(__file__).resolve().parents[1]


def run_smoke_tests() -> int:
    print("[Smoke] Starting kshard package and skill validation...")

    try:
        import kshard
        from kshard.cli import app
    except ImportError as exc:
        sys.stderr.write(f"[Smoke] ERROR: Failed to import kshard: {exc}\n")
        return 1

    if kshard.__version__ != EXPECTED_VERSION:
        sys.stderr.write(
            f"[Smoke] ERROR: Version mismatch! Expected {EXPECTED_VERSION}, got {kshard.__version__}\n"
        )
        return 2

    skills_manifest_path = REPO_ROOT / ".agents" / "skills.json"
    if not skills_manifest_path.is_file():
        sys.stderr.write("[Smoke] ERROR: Missing .agents/skills.json\n")
        return 3

    manifest = json.loads(skills_manifest_path.read_text(encoding="utf-8"))
    skills = manifest.get("skills") or []
    if not skills or skills[0].get("name") != "kshard":
        sys.stderr.write("[Smoke] ERROR: Invalid .agents/skills.json entry\n")
        return 4

    skill_md_path = REPO_ROOT / str(skills[0]["canonical_path"])
    if not skill_md_path.is_file():
        sys.stderr.write(f"[Smoke] ERROR: Missing skill file {skill_md_path}\n")
        return 5

    raw_skill = skill_md_path.read_text(encoding="utf-8")
    parts = raw_skill.split("---", 2)
    if len(parts) < 3:
        sys.stderr.write("[Smoke] ERROR: SKILL.md missing YAML frontmatter\n")
        return 6

    frontmatter = yaml.safe_load(parts[1])
    if not isinstance(frontmatter, dict) or str(frontmatter.get("version")) != EXPECTED_VERSION:
        sys.stderr.write("[Smoke] ERROR: SKILL.md frontmatter version mismatch\n")
        return 7

    if app.info.name != "kshard":
        sys.stderr.write("[Smoke] ERROR: CLI app name mismatch\n")
        return 8

    print(f"[Smoke] SUCCESS: kshard v{kshard.__version__} and SKILL.md verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_smoke_tests())

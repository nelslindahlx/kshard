"""Repository governance and hygiene meta-tests."""

from __future__ import annotations

import importlib.util
import subprocess
import tomllib
from pathlib import Path

import yaml

import kshard

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_AGENTS_BYTES = 24_000
FORBIDDEN_LOCAL_PREFIXES = (
    "/Users" + "/",
    "C:\\Users" + "\\",
    "file:" + "///",
)
DISALLOWED_CORE_DEPENDENCIES = frozenset(
    {
        "knowledgereduce",
        "openai",
        "anthropic",
        "google-generativeai",
        "torch",
        "transformers",
        "peft",
        "trl",
        "accelerate",
        "datasets",
        "mlx",
        "mlx-lm",
        "sentence-transformers",
        "mcp",
    }
)


def test_agents_md_byte_identical_and_bounded() -> None:
    root_agents = REPO_ROOT / "AGENTS.md"
    dot_agents = REPO_ROOT / ".agents" / "AGENTS.md"
    assert root_agents.is_file()
    assert dot_agents.is_file()
    root_bytes = root_agents.read_bytes()
    dot_bytes = dot_agents.read_bytes()
    assert root_bytes == dot_bytes, "AGENTS.md and .agents/AGENTS.md must stay byte-identical"
    assert len(root_bytes) < MAX_AGENTS_BYTES


def test_apache_license_present() -> None:
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0" in text


def test_workflows_are_workflow_dispatch_only() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert workflows_dir.is_dir()
    yml_files = list(workflows_dir.glob("*.yml")) + list(workflows_dir.glob("*.yaml"))
    assert yml_files, "Expected at least one manual workflow file"
    for wf in yml_files:
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)
        triggers = parsed.get("on") if "on" in parsed else parsed.get(True)
        assert isinstance(triggers, dict), f"{wf.name} must define explicit triggers"
        assert set(triggers.keys()) == {"workflow_dispatch"}, (
            f"{wf.name} must only trigger via workflow_dispatch (got {set(triggers.keys())})"
        )


def test_semver_parity_and_core_dependency_boundaries() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    version = kshard.__version__
    assert project["version"] == version

    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert isinstance(citation, dict)
    assert citation["version"] == version

    skill_raw = (REPO_ROOT / ".agents" / "skills" / "kshard" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    parts = skill_raw.split("---", 2)
    assert len(parts) >= 3
    skill_meta = yaml.safe_load(parts[1])
    assert isinstance(skill_meta, dict)
    assert str(skill_meta["version"]) == version

    smoke_spec = importlib.util.spec_from_file_location(
        "smoke_skill", REPO_ROOT / "scripts" / "smoke_skill.py"
    )
    assert smoke_spec is not None and smoke_spec.loader is not None
    smoke_mod = importlib.util.module_from_spec(smoke_spec)
    smoke_spec.loader.exec_module(smoke_mod)
    assert version == smoke_mod.EXPECTED_VERSION

    deps = [
        d.split(">=")[0].split("<")[0].split("==")[0].split(";")[0].strip().lower()
        for d in project["dependencies"]
    ]
    for dep in deps:
        assert dep not in DISALLOWED_CORE_DEPENDENCIES, f"Disallowed core dependency: {dep}"


def test_zero_machine_local_paths_in_repo_files() -> None:
    scan_roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "tests",
        REPO_ROOT / "benchmarks",
        REPO_ROOT / "scripts",
        REPO_ROOT / "examples",
        REPO_ROOT / "configs",
        REPO_ROOT / "schemas",
        REPO_ROOT / "docs",
        REPO_ROOT / ".github",
        REPO_ROOT / ".agents",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "CODE_OF_CONDUCT.md",
        REPO_ROOT / "lessons_learned.md",
    ]
    files: list[Path] = []
    for entry in scan_roots:
        if entry.is_file():
            files.append(entry)
        elif entry.is_dir():
            for p in entry.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    files.append(p)

    for path in files:
        text = path.read_text(encoding="utf-8")
        for prefix in FORBIDDEN_LOCAL_PREFIXES:
            assert prefix not in text, f"Forbidden machine-local path prefix {prefix!r} in {path}"


def test_zero_tracked_pyc_and_no_package_files_gitignored() -> None:
    pyc_res = subprocess.run(
        ["git", "ls-files", "*.pyc"],  # noqa: S607
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert pyc_res.stdout.strip() == "", f"Tracked .pyc files detected: {pyc_res.stdout}"

    py_files = [
        str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        for p in (REPO_ROOT / "src" / "kshard").rglob("*.py")
    ]
    assert py_files, "Expected Python package files under src/kshard"
    ignore_res = subprocess.run(  # noqa: S603
        ["git", "check-ignore", *py_files],  # noqa: S607
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ignore_res.stdout.strip() == "", (
        f"Python package files under src/kshard must never be gitignored: {ignore_res.stdout}"
    )


def test_pre_pr_safety_gate_blocks_direct_main_push() -> None:
    gate_spec = importlib.util.spec_from_file_location(
        "pre_pr_safety_gate", REPO_ROOT / "scripts" / "hooks" / "pre_pr_safety_gate.py"
    )
    assert gate_spec is not None and gate_spec.loader is not None
    gate_mod = importlib.util.module_from_spec(gate_spec)
    gate_spec.loader.exec_module(gate_mod)

    denied = gate_mod.evaluate_command(
        "git push origin main", repo_root=REPO_ROOT, run_meta_suite=False
    )
    assert denied["decision"] == "deny"

    allowed = gate_mod.evaluate_command(
        "git push -u origin feat/milestone-1", repo_root=REPO_ROOT, run_meta_suite=False
    )
    assert allowed["decision"] == "allow"

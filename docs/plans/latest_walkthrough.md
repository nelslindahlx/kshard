# Latest Verification Walkthrough — Phase 0 Bootstrap

## Scope
Initialized the `kshard` v0.1.0 repository structure, `.kshard` technical specification (`docs/SPEC.md`), MVP local configs/seed lists, and full repository governance (`AGENTS.md`, `.agents/`, `.github/`, `Makefile`, `scripts/run_local_ci.py`, `scripts/github_pr_helper.py`, `scripts/hooks/pre_pr_safety_gate.py`, and `tests/meta/test_repo_invariants.py`).

## Verification Gates
- `canary`: Clean warning-free `import kshard` + `tests/meta/test_repo_invariants.py` (byte-identical `AGENTS.md`, `workflow_dispatch`-only workflows, 5-way SemVer parity, disallowed heavy/cloud core dependencies guard, zero machine-local paths, zero tracked `*.pyc`, `git check-ignore` package safety, and `pre_pr_safety_gate` direct-push denial).
- `skill`: `scripts/smoke_skill.py` offline package & `.agents/skills/kshard/SKILL.md` validation.
- `lint` & `typecheck`: `ruff check`, `ruff format --check`, and `mypy --strict src`.
- `test`, `golden`, & `examples`: Full `pytest --cov=kshard --cov-fail-under=90` coverage gate, `tests/golden/`, `benchmarks/`, and `examples/`.

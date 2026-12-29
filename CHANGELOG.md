# Changelog

All notable changes to **kshard** are documented in this file.

## [0.1.0] - 2026-12-28

### Added
- **Phase 0 Repository Bootstrap & Governance**:
  - Added `.kshard` v0.1 technical specification (`docs/SPEC.md`), MVP local configuration (`configs/mvp_local.yaml`), and seed concept lists (`configs/seeds/rust_async.yaml`, `configs/seeds/linux_ebpf.yaml`).
  - Established byte-identical `AGENTS.md` and `.agents/AGENTS.md` governance, `.agents/hooks.json` (`scripts/hooks/pre_pr_safety_gate.py`), `.agents/rules/`, `.agents/skills/kshard/SKILL.md`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `.pre-commit-config.yaml`, and manual-only (`workflow_dispatch`) GitHub Actions workflows (`manual_ci.yml`, `release.yml`).
  - Added stratified zero-GitHub-Actions-minutes local CI (`Makefile` + cross-platform `scripts/run_local_ci.py`), Maker/Checker PR tooling (`scripts/github_pr_helper.py`), and mechanical repository governance tests (`tests/meta/test_repo_invariants.py`).

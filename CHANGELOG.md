# Changelog

All notable changes to **kshard** are documented in this file.

## [0.1.0] - 2026-12-28

### Added
- **Milestone 1 — `.kshard` v0.1 Spec, `core-systems-v1` Ontology, Schemas & Container**:
  - Added `src/kshard/_security.py` (`ensure_within_base`, loopback-by-default `validate_endpoint_url`, identifier/SemVer/SHA-256 validators, and zip-slip/link-safe `validate_tar_member`).
  - Added `src/kshard/ontology.py` (`NodeType` 8 types, `RelationType` 16 predicates, `to_snake_case_id`, `format_ontology_prompt_guide`) and `src/kshard/models.py` (strict `extra="forbid"` Pydantic v2 models for `ShardManifest`, `ShardNode`, `ShardEdge`, `EvalProbe`, `ShardBundle`).
  - Added Draft 2020-12 JSON Schemas (`schemas/{manifest,node,edge,eval}.schema.json`) bundled into wheels via Hatchling `force-include`, `configs/mvp_local_8gb.yaml` (8 GB VRAM profile), `src/kshard/container.py` (`write_shard_directory`, `validate_shard`, `load_shard`, `pack_shard`, `unpack_shard`, `inspect_shard`), CLI subcommands (`validate`, `pack`, `unpack`, `inspect`), and Milestone 1 unit/acceptance tests (`tests/unit/test_security.py`, `tests/unit/test_ontology.py`, `tests/unit/test_container.py`).
- **Phase 0 Repository Bootstrap & Governance**:
  - Added `.kshard` v0.1 technical specification (`docs/SPEC.md`), MVP local configuration (`configs/mvp_local.yaml`), and seed concept lists (`configs/seeds/rust_async.yaml`, `configs/seeds/linux_ebpf.yaml`).
  - Established byte-identical `AGENTS.md` and `.agents/AGENTS.md` governance, `.agents/hooks.json` (`scripts/hooks/pre_pr_safety_gate.py`), `.agents/rules/`, `.agents/skills/kshard/SKILL.md`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `.pre-commit-config.yaml`, and manual-only (`workflow_dispatch`) GitHub Actions workflows (`manual_ci.yml`, `release.yml`).
  - Added stratified zero-GitHub-Actions-minutes local CI (`Makefile` + cross-platform `scripts/run_local_ci.py`), Maker/Checker PR tooling (`scripts/github_pr_helper.py`), and mechanical repository governance tests (`tests/meta/test_repo_invariants.py`).

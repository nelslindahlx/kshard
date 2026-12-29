## Summary
<!-- Concise summary of what changed and why. -->

## Linked Issue
<!-- Reference resolved or related GitHub issues, e.g. Closes #123 or Related to #123 -->

## Maker Checklist
- [ ] Changes live on a dedicated feature branch targeting `main` (never pushed directly to `main`).
- [ ] Local CI ran and passed on the latest commit (`make local-ci` / `uv run --no-sync python scripts/run_local_ci.py --stage local-ci`: canary meta-gate, skill smoke, `ruff check`, `ruff format --check`, `mypy --strict src`, `pytest --cov-fail-under=90`, `golden`, and `examples/*.py`).
- [ ] Regression and negative tests cover new behavior/edge cases.
- [ ] Zero tracked `*.pyc` files and zero leaked machine-local paths.
- [ ] `CHANGELOG.md`, `lessons_learned.md`, and `docs/plans/implementation_plan.md` updated as appropriate.

## Checker Review
<!-- Completed independently by the Checker reviewer prior to merge. -->
- [ ] Diff reviewed (`git diff origin/main...HEAD`) for correctness, security invariants (loopback guard, archive/path containment), `.kshard` schema/checksum integrity, and `eval.jsonl` holdout anti-leakage.
- [ ] Test assertions and edge cases audited (no relaxed/skipped assertions hiding bugs).
- [ ] Local CI verification outputs and timings recorded honestly.
- [ ] Merged cleanly via `scripts/github_pr_helper.py --merge --pr <N> --delete-branch` (or `gh pr merge --squash --delete-branch`) and audited via `--audit`.

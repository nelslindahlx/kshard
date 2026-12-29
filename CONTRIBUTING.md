# Contributing to kshard

1. **Setup**: Install [uv](https://docs.astral.sh/uv/) and run `uv sync --extra dev`.
2. **Branching**: Never commit directly to `main`. Create a dedicated feature branch (`feat/...`, `fix/...`, `chore/...`, `docs/...`, `refactor/...`) and retire it after squash-merge.
3. **Local CI**: Every PR must pass `make local-ci` (or `uv run --no-sync python scripts/run_local_ci.py --stage local-ci`: `canary`, `skill`, `lint`, `typecheck`, `test`, `golden`, and `examples`) on the head commit.
4. **Pull Requests**: Use `.github/pull_request_template.md`, complete both Maker and Checker reviews, squash-merge with `--delete-branch`, and verify `make audit-prs` (`uv run --no-sync python scripts/github_pr_helper.py --audit`) exits `0`.

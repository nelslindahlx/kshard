# Lessons Learned

- Keep `AGENTS.md` and `.agents/AGENTS.md` byte-identical with LF line endings enforced via `.gitattributes` (`* text=auto eol=lf`), and verify the invariant mechanically in `tests/meta/test_repo_invariants.py`.
- Keep core `pyproject.toml` dependencies lightweight and pure-Python/portable (`pydantic`, `httpx`, `typer`, `rich`, `pyyaml`, `networkx`, `numpy`, `zstandard`, `jsonschema`), isolating heavy ML/training libraries (`torch`, `transformers`, `peft`, `trl`, `mlx-lm`, `sentence-transformers`) strictly behind optional extras so offline local CI finishes in seconds.
- Always anchor root output directory ignores (`/work/`, `/shards/`, `/adapters/`, `/reports/`) in both `.gitignore` and Hatchling `sdist` excludes, and verify `git check-ignore` in `tests/meta/test_repo_invariants.py` so subpackages under `src/kshard/` are never silently omitted from Git or source distributions.
- Provide `scripts/run_local_ci.py` alongside `Makefile` so every stratified local CI tier (`canary`, `skill`, `lint`, `typecheck`, `smoke-pr`, `test`, `golden`, `examples`, `local-ci`) runs identically across Windows PowerShell, macOS, and Linux without requiring GNU `make` on Windows.

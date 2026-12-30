# `kshard` — Portable Knowledge Graph Shard Standard (v0.1)

`kshard` is an open, model-agnostic portable knowledge graph shard standard (`.kshard`) and local-first MVP pipeline for extracting coding & systems engineering knowledge from open-weight models, validating and packaging shards, and picking them up via **zero-training GraphRAG** or **LoRA weight injection** on lean target models.

See [docs/SPEC.md](docs/SPEC.md) for the complete `.kshard` v0.1 technical specification and [AGENTS.md](AGENTS.md) for repository governance, stratified local CI, and the Maker/Checker PR workflow.

## Bundle Format (`.kshard` / `.kshard.tar.zst`)

Every `.kshard` directory or Zstandard archive contains four diffable, streamable files at its root:

- `manifest.json` — Spec version, shard metadata, ontology identifier (`core-systems-v1`), provenance, counts, and SHA-256 checksums.
- `nodes.jsonl` — Typed canonical entities (`Concept`, `Tool`, `Protocol`, `Mechanism`, `DataStructure`, `Runtime`, `ErrorMode`, `API`).
- `edges.jsonl` — Validated directed relationships with consensus counts, confidence scores, and evidence.
- `eval.jsonl` — Bundled single-hop, multi-hop, and reverse-direction evaluation probes for immediate retention verification.

## Quickstart & Stratified Local CI

```bash
# Sync virtual environment and dev dependencies
uv sync --extra dev

# Run full zero-GitHub-Actions-minutes stratified local CI (macOS / Linux / Windows)
uv run --no-sync python scripts/run_local_ci.py --stage local-ci
# Or via GNU Make:
make local-ci

# Fast PR smoke gate (<10s canary + skill + lint + strict mypy + unit tests)
uv run --no-sync python scripts/run_local_ci.py --stage smoke-pr
```

## CLI Overview

```bash
kshard extract --config configs/mvp_local.yaml --seeds configs/seeds/rust_async.yaml --out work/raw_rust/
kshard build --raw work/raw_rust/ --shard-id systems.rust-async --out shards/systems.rust-async.kshard
kshard validate shards/systems.rust-async.kshard
kshard pack shards/systems.rust-async.kshard --out shards/systems.rust-async.kshard.tar.zst
kshard inspect shards/systems.rust-async.kshard
kshard query --shard shards/systems.rust-async.kshard --model Qwen/Qwen2.5-3B-Instruct --prompt "..."
kshard compile-lora --shards shards/systems.rust-async.kshard --base-model Qwen/Qwen2.5-3B-Instruct --out adapters/rust_async_lora
kshard merge-lora --adapters adapters/rust_async_lora --adapters adapters/linux_ebpf_lora --method ties --out adapters/stacked_ties_lora
kshard eval --shards shards/systems.rust-async.kshard --config configs/mvp_local_8gb.yaml --hf-local --single-adapter adapters/rust_async_lora --stacked-adapter adapters/stacked_ties_lora --out reports/mvp_eval.md
kshard diff shards/systems.rust-async.kshard shards/systems.linux-ebpf.kshard --out reports/shard_diff.md
kshard compose --shards shards/systems.rust-async.kshard --shards shards/systems.linux-ebpf.kshard --shard-id systems.rust-ebpf-union --mode union --out shards/systems.rust-ebpf-union.kshard
kshard export-kr shards/systems.rust-async.kshard --out work/rust_async_kr.json
kshard import-kr work/rust_async_kr.json --out shards/imported.rust-async.kshard
kshard mcp --workspace-root .
```

## Implementation Milestones

1. **Milestone 1:** Spec, `core-systems-v1` ontology, JSON schemas, Pydantic v2 models, and container `pack`/`unpack`/`validate`/`inspect`.
2. **Milestone 2:** Multi-model seeded BFS extraction, embedding canonicalization, cross-model consensus, and `eval.jsonl` generation.
3. **Milestone 3:** Mode A zero-training GraphRAG 2-hop retriever and `kshard query`.
4. **Milestone 4:** Mode B random-walk verbalizer and hardware-aware LoRA compiler (`mlx-lm` / `peft`).
5. **Milestone 5:** Full MVP build (`systems.rust-async`, `systems.linux-ebpf`) and 4-mode evaluation benchmark report.

## License

Apache-2.0. See [LICENSE](LICENSE).

# Changelog

All notable changes to **kshard** are documented in this file.

## [Unreleased]

### Added
- **Dense Neural HF Embeddings (`BAAI/bge-small-en-v1.5`), Shard Algebra (`kshard diff` & `kshard compose`), and 10-Tool MCP Parity (`PR #6`)**:
  - Added `scripts/embed_hf_local.py` and `HFSubprocessEmbeddingClient` (`embeddings.provider: huggingface`) for GPU/CPU CLS-pooled L2-normalized `BAAI/bge-small-en-v1.5` dense neural embeddings without adding `torch`/`transformers` to core dependencies, plus `/api/embed` native fallback in `OllamaEmbeddingClient`.
  - Added `src/kshard/compose.py` (`diff_shards`, `render_shard_diff_markdown`, `compose_shards` supporting `union`, `intersection`, and `difference` with automatic zero-orphan verification and fresh `eval.jsonl` probe synthesis) and `kshard diff` / `kshard compose` CLI commands.
  - Added `diff_shards` and `compose_shards` tools to `KShardMCPServer` (10 workspace-sandboxed MCP tools total).

## [0.3.0] - 2026-12-29

### Added & Hardened
- **Zero-Dependency Workspace-Sandboxed `stdio` MCP Server & Stratified Eval Sampling (`PR #5`)**:
  - Added `src/kshard/mcp/server.py` (`KShardMCPServer`, `kshard mcp --workspace-root .`, `docs/mcp_antigravity.md`, and `tests/unit/test_mcp_server.py`) implementing newline-delimited JSON-RPC 2.0 over `stdio` with 8 `ensure_within_base`-sandboxed tools (`list_shards`, `inspect_shard`, `validate_shard`, `query_subgraph`, `list_eval_probes`, `export_kr_layer`, `import_kr_layer`, `list_lora_adapters`), 3 resources, and 2 agent workflow prompts while keeping `mcp` outside core `project.dependencies`.
  - Updated `src/kshard/eval/runner.py` (`_select_stratified_probes`) so `--max-probes` subset benchmarks sample round-robin across `single_hop`, `multi_hop`, and `reverse_direction` probes instead of slicing only the leading `single_hop` block.
  - Verified live two-shard RTX 3070 Ti benchmark: trained `systems.linux-ebpf` 4-bit NF4 QLoRA in `35.85s` (`3,317.5 MiB` peak VRAM), TIES-merged all `504` `BF16` `.safetensors` tensors on disk (`kshard merge-lora --method ties`), and executed `kshard eval --hf-local` across all 4 modes on `Qwen/Qwen2.5-3B-Instruct` (Mode A 2-hop GraphRAG lifting retention from `55.0%` $\rightarrow$ `80.0%` with `100.0%` coding sanity across all 4 modes).
- **Pure-NumPy `.safetensors` TIES/Linear Adapter Merger & Unified Single-Load HF 4-Bit Evaluator (`PR #4`)**:
  - Added `src/kshard/pickup/safetensors_io.py` (`F32`, `F16`, `BF16` reader/writer without requiring `torch` in core CI), `merge_peft_adapters_on_disk` in `src/kshard/pickup/lora_peft.py`, and `kshard merge-lora --method ties|linear`.
  - Added persistent single-load HuggingFace 4-bit NF4 base + multi-adapter worker (`scripts/eval_hf_local.py`, `src/kshard/eval/hf_local.py`) and `kshard eval --hf-local` so `baseline`, `graphrag`, `lora_single`, and `lora_stacked` evaluate on the exact same in-VRAM 4-bit checkpoint (`tests/unit/test_safetensors_and_hf_eval.py`).

## [0.2.0] - 2026-12-29

### Added & Verified
- **Windows CUDA `transformers 5.x` Kernel Compatibility & Live RTX 3070 Ti 4-Bit QLoRA Verification (`PR #3`)**:
  - Updated `scripts/train_peft.py` and `src/kshard/eval/lora_responder.py` to pass `dtype=` and automatically disable Triton-dependent HuggingFace Hub kernels (`use_kernels=False`) when `triton` is absent on Windows CUDA.
  - Verified live 1-epoch 4-bit NF4 QLoRA smoke training of `Qwen/Qwen2.5-3B-Instruct` on `systems.rust-async.kshard.tar.zst` (`NVIDIA GeForce RTX 3070 Ti`, `bf16`, `48` train / `12` valid samples, `35.93s` wall-clock time, `3,316.5 MiB` peak VRAM, `train_loss=3.2521`) and live post-train `LivePEFTAdapterResponder` inference.
- **4-Bit NF4 QLoRA 8 GB VRAM Hardening & Telemetry (`PR #2`)**:
  - Updated `scripts/train_peft.py` with `peft.prepare_model_for_kbit_training`, chat-template `"text"` pre-rendering, cross-version `trl.SFTConfig` / `SFTTrainer` signature handling, `max_train_samples` smoke slicing, and `training_metrics.json` (`train_loss`, `peak_vram_mb`, `wall_time_seconds`, `device`).
  - Added `--max-train-samples` and `--python-bin` (with automatic `/.venv-gpu/` CUDA interpreter discovery) to `kshard compile-lora`, plus `tests/unit/test_qlora_hardening.py` bringing `LivePEFTAdapterResponder` to 100% unit test coverage.
- **Bidirectional KnowledgeReduce `v1.6.1` & `BeliefAudit` Interoperability (`PR #1`)**:
  - Added `src/kshard/interop/kr_schema.py` and `src/kshard/interop/bridge.py` implementing exact 25-key `KRClaim` parity, `schema_version="1.0"` JSON and zero-padded sharded JSONL (`manifest.json` + `*_00001.jsonl`) import/export, `validate_kr_layer_integrity`, and default `needs_review=True` skew filtering for `BeliefAudit` layers.
  - Added `kshard export-kr` and `kshard import-kr` CLI commands, `tests/unit/test_kr_interop.py`, and golden contract suite `benchmarks/kr_interop_contract_benchmark.py`.

## [0.1.0] - 2026-12-28

### Added
- **Milestone 5 — 4-Mode Evaluation Harness, 30-Problem Coding Sanity Suite & Full MVP Pipeline**:
  - Added bundled 30-problem Python/Rust coding sanity suite (`src/kshard/eval/sanity_coding.jsonl`), 4-mode evaluation runner (`src/kshard/eval/runner.py`) with `required_concepts` recall + fail-closed `0/1/2` LLM judge prohibiting self-grading, lazy live PEFT adapter responder (`src/kshard/eval/lora_responder.py`), and Markdown/JSON benchmark report writer (`src/kshard/eval/report.py`).
  - Wired `kshard eval` CLI subcommand and verified full two-shard (`systems.rust-async` + `systems.linux-ebpf`) extract $\rightarrow$ build $\rightarrow$ validate $\rightarrow$ pack $\rightarrow$ compile-lora $\rightarrow$ 4-mode eval lifecycle (`tests/unit/test_eval_harness.py`, `tests/integration/test_full_mvp_pipeline.py`).
- **Milestone 4 — Mode B Anti-Leakage Verbalizer & Hardware-Aware MLX/PEFT LoRA Compiler**:
  - Added bundled general coding instruction replay bank (`src/kshard/pickup/replay_bank.py`) and 4-format random-walk verbalizer (`src/kshard/pickup/verbalizer.py`) covering every shard edge $\ge 3\times$, mixing 20% general coding replay data, and enforcing mechanical zero-leakage verification (`verify_no_eval_leakage`) against `eval.jsonl`.
  - Added decoupled Apple Silicon MLX (`src/kshard/pickup/lora_mlx.py`, `scripts/train_mlx.py`) and CUDA/CPU PEFT + 4-bit NF4 QLoRA compilers plus linear/TIES multi-adapter merging (`src/kshard/pickup/lora_peft.py`, `scripts/train_peft.py`), `kshard compile-lora`, and `tests/unit/test_verbalizer_and_lora.py`.
- **Milestone 3 — Mode A Zero-Training 2-Hop GraphRAG Pickup**:
  - Added `src/kshard/pickup/graphrag.py` (`GraphRAGIndex`, `RetrievedSubgraph`, `GraphRAGResponse`) over `networkx.MultiDiGraph` + L2-normalized `float32` node embeddings with bidirectional 2-hop confidence-ranked traversal, `max_context_tokens` budget truncation, and `[KNOWLEDGE SHARD: <id>]` prompt serialization.
  - Wired `kshard query`, added `examples/offline_graphrag_demo.py`, and verified bidirectional 2-hop retrieval & CLI execution in `tests/unit/test_graphrag.py`.
- **Milestone 2 — Multi-Model Seeded BFS Extraction, Canonicalization, Consensus & Bundled Eval**:
  - Added strict configuration models (`src/kshard/config.py`) and loopback-guarded OpenAI-compatible/Ollama chat & embedding clients plus deterministic offline `MockLLMClient` & `HashingEmbeddingClient` (`src/kshard/llm_client.py`).
  - Added resumable BFS prober with line-1 `CheckpointHeader` identity verification and 1-retry JSON repair (`src/kshard/extract/prober.py`), Union-Find embedding + binary LLM-judge deduplicator (`src/kshard/extract/canonicalizer.py`), cross-model `consensus_count >= 2` promotion + degree-0 orphan pruning (`src/kshard/extract/consensus.py`), 30/40/30 `single_hop`/`multi_hop`/`reverse_direction` probe sampler with `holdout_meta.json` sidecar (`src/kshard/extract/eval_gen.py`, `src/kshard/extract/builder.py`), `kshard extract` & `kshard build`, and `tests/unit/test_canonicalizer.py`.
- **Milestone 1 — `.kshard` v0.1 Spec, `core-systems-v1` Ontology, Schemas & Container**:
  - Added `src/kshard/_security.py` (`ensure_within_base`, loopback-by-default `validate_endpoint_url`, identifier/SemVer/SHA-256 validators, and zip-slip/link-safe `validate_tar_member`).
  - Added `src/kshard/ontology.py` (`NodeType` 8 types, `RelationType` 16 predicates, `to_snake_case_id`, `format_ontology_prompt_guide`) and `src/kshard/models.py` (strict `extra="forbid"` Pydantic v2 models for `ShardManifest`, `ShardNode`, `ShardEdge`, `EvalProbe`, `ShardBundle`).
  - Added Draft 2020-12 JSON Schemas (`schemas/{manifest,node,edge,eval}.schema.json`) bundled into wheels via Hatchling `force-include`, `configs/mvp_local_8gb.yaml` (8 GB VRAM profile), `src/kshard/container.py` (`write_shard_directory`, `validate_shard`, `load_shard`, `pack_shard`, `unpack_shard`, `inspect_shard`), CLI subcommands (`validate`, `pack`, `unpack`, `inspect`), and Milestone 1 unit/acceptance tests (`tests/unit/test_security.py`, `tests/unit/test_ontology.py`, `tests/unit/test_container.py`).
- **Phase 0 Repository Bootstrap & Governance**:
  - Added `.kshard` v0.1 technical specification (`docs/SPEC.md`), MVP local configuration (`configs/mvp_local.yaml`), and seed concept lists (`configs/seeds/rust_async.yaml`, `configs/seeds/linux_ebpf.yaml`).
  - Established byte-identical `AGENTS.md` and `.agents/AGENTS.md` governance, `.agents/hooks.json` (`scripts/hooks/pre_pr_safety_gate.py`), `.agents/rules/`, `.agents/skills/kshard/SKILL.md`, `CITATION.cff`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `.pre-commit-config.yaml`, and manual-only (`workflow_dispatch`) GitHub Actions workflows (`manual_ci.yml`, `release.yml`).
  - Added stratified zero-GitHub-Actions-minutes local CI (`Makefile` + cross-platform `scripts/run_local_ci.py`), Maker/Checker PR tooling (`scripts/github_pr_helper.py`), and mechanical repository governance tests (`tests/meta/test_repo_invariants.py`).

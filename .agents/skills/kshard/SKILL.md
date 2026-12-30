---
name: kshard
description: "Extract, validate, pack, inspect, query (2-hop GraphRAG), compile (MLX/PEFT LoRA), and evaluate portable .kshard knowledge graph shards from open-weight models."
version: 0.3.0
author: Nels Lindahl
license: Apache-2.0
platforms: [linux, macos, windows]
category: software-development
metadata:
  hermes:
    tags: [knowledge-graph, graphrag, lora, distillation, open-weight-models, kshard]
    related_skills: []
---

# kshard Agent Skill

Use the installed `kshard` package and CLI from this repository to extract, validate, package, and pick up portable `.kshard` v0.1 knowledge graph bundles.

## Core CLI Workflows

1. **Extract & Build a `.kshard` Bundle**:
   ```bash
   uv run kshard extract --config configs/mvp_local.yaml --seeds configs/seeds/rust_async.yaml --out work/raw_rust/
   uv run kshard build --raw work/raw_rust/ --shard-id systems.rust-async --out shards/systems.rust-async.kshard
   ```

2. **Validate, Inspect & Pack/Unpack**:
   ```bash
   uv run kshard validate shards/systems.rust-async.kshard
   uv run kshard inspect shards/systems.rust-async.kshard
   uv run kshard pack shards/systems.rust-async.kshard --out shards/systems.rust-async.kshard.tar.zst
   uv run kshard unpack shards/systems.rust-async.kshard.tar.zst --out shards/unpacked.kshard
   ```

3. **Mode A (Zero-Training 2-Hop GraphRAG) & Mode B (LoRA Compiler)**:
   ```bash
   uv run kshard query --shard shards/systems.rust-async.kshard --model Qwen/Qwen2.5-3B-Instruct --prompt "How does Waker interact with Poll?"
   uv run kshard compile-lora --shards shards/systems.rust-async.kshard --base-model Qwen/Qwen2.5-3B-Instruct --out adapters/rust_async_lora
   ```

4. **4-Mode Retention & Coding Sanity Evaluation**:
   ```bash
   uv run kshard eval --shards shards/systems.rust-async.kshard --config configs/mvp_local.yaml --out reports/mvp_eval.md
   ```

5. **Bidirectional KnowledgeReduce `v1.6.1` & BeliefAudit Interop**:
   ```bash
   uv run kshard export-kr shards/systems.rust-async.kshard --out work/rust_kr.json
   uv run kshard export-kr shards/systems.rust-async.kshard --out work/rust_kr_sharded --sharded
   uv run kshard import-kr work/rust_kr.json --out shards/imported.kshard
   ```

6. **Start the Workspace-Sandboxed `stdio` MCP Server**:
   ```bash
   uv run kshard mcp --workspace-root .
   ```

## Guardrails & Invariants

- Enforce the fixed `core-systems-v1` ontology (`NodeType` and `RelationType`) and SHA-256 payload checksums in `manifest.json`.
- Keep HTTP endpoints loopback-only (`localhost`, `127.0.0.1`, `::1`) unless remote endpoints are explicitly opted into.
- Never allow `eval.jsonl` probes to leak into LoRA verbalization training corpora.

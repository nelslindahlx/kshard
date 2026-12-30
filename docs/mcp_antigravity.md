# `kshard` `stdio` MCP Server Guide

`kshard` ships a **zero-dependency stdlib JSON-RPC 2.0 `stdio` MCP server** (`kshard mcp`) so AI agents in Antigravity, Hermes, Claude Desktop, Cursor, or custom MCP hosts can discover `.kshard` bundles, retrieve Mode A 2-hop GraphRAG subgraphs at zero training cost, validate checksums, inspect Mode B LoRA adapters, and convert shards to/from KnowledgeReduce `v1.6.1` / `BeliefAudit` without adding any external MCP SDK to core dependencies.

---

## Configuration (`mcp_config.json`)

Point your MCP client at a `kshard` workspace directory:

```json
{
  "mcpServers": {
    "kshard": {
      "command": "uv",
      "args": [
        "--directory",
        "<path-to-kshard>",
        "run",
        "--no-sync",
        "kshard",
        "mcp",
        "--workspace-root",
        "<path-to-kshard>"
      ]
    }
  }
}
```

Every file and directory argument passed to MCP tools is strictly sandboxed inside `--workspace-root` via `ensure_within_base`; any path traversal outside the workspace root fails closed.

---

## Available MCP Tools (10)

| Tool | Purpose |
| :--- | :--- |
| `list_shards` | Discover `.kshard` directories and `.kshard.tar.zst` archives under `shards_root`. |
| `inspect_shard` | Inspect manifest provenance, `NodeType` / `RelationType` / `ProbeType` distributions, and graph health. |
| `validate_shard` | Verify Draft 2020-12 JSON Schemas, `core-systems-v1` ontology membership, SHA-256 checksums, and zero-orphan integrity. |
| `query_subgraph` | Retrieve a token-budgeted 2-hop bidirectional `[KNOWLEDGE SHARD]` GraphRAG context block across 1+ shards. |
| `list_eval_probes` | List bundled `eval.jsonl` probes filtered by `single_hop`, `multi_hop`, or `reverse_direction`. |
| `export_kr_layer` | Export a `.kshard` bundle into a KnowledgeReduce `v1.6.1` / `BeliefAudit` JSON file or sharded JSONL directory. |
| `import_kr_layer` | Import a KnowledgeReduce `v1.6.1` / `BeliefAudit` layer into a validated `.kshard` bundle (`needs_review` excluded by default). |
| `list_lora_adapters` | Discover compiled, GPU-trained, and TIES-merged Mode B LoRA adapters under `adapters_root`. |
| `diff_shards` | Structural & confidence diff between two `.kshard` bundles (added/removed nodes & edges, confidence shifts, predicate conflicts). |
| `compose_shards` | Compose 2+ `.kshard` bundles via `union`, `intersection`, or `difference` into a validated zero-orphan shard. |

---

## Resources (3) & Prompts (2)

- **Resources**:
  - `kshard://ontology/core-systems-v1` — Allowed `NodeType` (8) and `RelationType` (16) predicate specifications.
  - `kshard://workspace/shards` — Live catalog of `.kshard` bundles under `<workspace-root>/shards`.
  - `kshard://workspace/adapters` — Live catalog of LoRA adapters under `<workspace-root>/adapters`.
- **Prompts**:
  - `shard_grounded_systems_answer` — Zero-training 2-hop GraphRAG retrieval and grounded answering workflow.
  - `shard_portability_audit` — Checksum/orphan validation, probe balance audit, and KnowledgeReduce `v1.6.1` export workflow.

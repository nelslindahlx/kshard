"""Zero-dependency stdlib JSON-RPC 2.0 stdio MCP server for `.kshard` bundles."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from kshard import SPEC_VERSION, __version__
from kshard._security import ensure_within_base
from kshard.compose import ShardComposeMode, compose_shards, diff_shards
from kshard.container import (
    ShardValidationError,
    inspect_shard,
    load_shard,
    validate_shard,
)
from kshard.interop import (
    KRShardFormatError,
    export_kr_json,
    export_kr_sharded,
    kr_layer_to_kshard,
    kshard_to_kr_layer,
    load_kr_layer_auto,
)
from kshard.llm_client import HashingEmbeddingClient
from kshard.models import ProbeType
from kshard.ontology import (
    CORE_SYSTEMS_ONTOLOGY_ID,
    RELATION_MEANINGS,
    NodeType,
    RelationType,
)
from kshard.pickup.graphrag import GraphRAGIndex

DEFAULT_MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "list_shards",
        "description": "Discover .kshard directories and .kshard.tar.zst archives under shards_root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shards_root": {
                    "type": "string",
                    "description": "Relative directory under workspace_root containing .kshard bundles.",
                    "default": "shards",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_shard",
        "description": "Inspect manifest provenance, node/relation/probe distributions, and graph health for a .kshard bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_path": {
                    "type": "string",
                    "description": "Relative path to a .kshard directory or .kshard.tar.zst archive.",
                }
            },
            "required": ["shard_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_shard",
        "description": "Validate JSON Schemas, core-systems-v1 ontology membership, SHA-256 checksums, and referential integrity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_path": {"type": "string"},
                "no_orphans": {"type": "boolean", "default": True},
            },
            "required": ["shard_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_subgraph",
        "description": "Retrieve a token-budgeted Mode A 2-hop bidirectional GraphRAG subgraph context block across 1+ .kshard bundles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "prompt": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 25, "default": 5},
                "hops": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2},
                "max_context_tokens": {
                    "type": "integer",
                    "minimum": 128,
                    "maximum": 8192,
                    "default": 1500,
                },
            },
            "required": ["shard_paths", "prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_eval_probes",
        "description": "List bundled eval.jsonl retention probes from a .kshard bundle, optionally filtered by probe_type.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_path": {"type": "string"},
                "probe_type": {
                    "type": "string",
                    "enum": [p.value for p in ProbeType],
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20},
            },
            "required": ["shard_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "export_kr_layer",
        "description": "Export a .kshard bundle into a KnowledgeReduce v1.6.1 / BeliefAudit JSON file or sharded JSONL directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_path": {"type": "string"},
                "output_path": {"type": "string"},
                "sharded": {"type": "boolean", "default": False},
                "shard_size": {"type": "integer", "minimum": 1, "default": 100},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["shard_path", "output_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "import_kr_layer",
        "description": "Import a KnowledgeReduce v1.6.1 / BeliefAudit JSON or sharded directory into a validated .kshard bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "shard_id": {"type": "string"},
                "include_flagged": {"type": "boolean", "default": False},
                "target_probes": {"type": "integer", "minimum": 1, "default": 30},
            },
            "required": ["source_path", "output_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_lora_adapters",
        "description": "Discover compiled, trained, or TIES-merged Mode B LoRA adapter directories under adapters_root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "adapters_root": {"type": "string", "default": "adapters"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "diff_shards",
        "description": "Compare two .kshard bundles and report added/removed nodes & edges, confidence shifts, and predicate conflicts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "left_path": {"type": "string"},
                "right_path": {"type": "string"},
                "min_confidence_delta": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.05,
                },
            },
            "required": ["left_path", "right_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compose_shards",
        "description": "Compose 2+ .kshard bundles via union, intersection, or difference into a validated zero-orphan .kshard bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "shard_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                },
                "output_dir": {"type": "string"},
                "shard_id": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": [m.value for m in ShardComposeMode],
                    "default": "union",
                },
                "title": {"type": "string"},
                "domain": {"type": "string"},
                "target_probes": {"type": "integer", "minimum": 1, "default": 50},
            },
            "required": ["shard_paths", "output_dir", "shard_id"],
            "additionalProperties": False,
        },
    },
]

MCP_RESOURCES: list[dict[str, str]] = [
    {
        "uri": "kshard://ontology/core-systems-v1",
        "name": "Core Systems Ontology v1 Specification",
        "description": "Allowed NodeType (8) and RelationType (16) definitions for .kshard v0.1 bundles.",
        "mimeType": "application/json",
    },
    {
        "uri": "kshard://workspace/shards",
        "name": "Workspace .kshard Bundles Index",
        "description": "Live catalog of .kshard directories and .kshard.tar.zst archives under <workspace_root>/shards.",
        "mimeType": "application/json",
    },
    {
        "uri": "kshard://workspace/adapters",
        "name": "Workspace Mode B LoRA Adapters Index",
        "description": "Summary of compiled, GPU-trained, and TIES-merged LoRA adapters under <workspace_root>/adapters.",
        "mimeType": "application/json",
    },
]

MCP_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "shard_grounded_systems_answer",
        "description": "Retrieve a 2-hop .kshard GraphRAG subgraph and answer a systems engineering query grounded in consensus facts.",
        "arguments": [
            {
                "name": "shard_path",
                "description": "Relative path to the .kshard bundle.",
                "required": True,
            },
            {
                "name": "question",
                "description": "Technical systems question to answer.",
                "required": True,
            },
        ],
    },
    {
        "name": "shard_portability_audit",
        "description": "Validate .kshard integrity, inspect graph health & probe balance, and export a KnowledgeReduce v1.6.1 layer.",
        "arguments": [
            {
                "name": "shard_path",
                "description": "Relative path to the .kshard bundle to audit.",
                "required": True,
            }
        ],
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def list_workspace_shards(
    shards_root: str = "shards",
    *,
    base_dir: Path,
) -> list[dict[str, Any]]:
    """Discover `.kshard` directories and `.kshard.tar.zst` archives within `base_dir`."""
    target = ensure_within_base(base_dir / shards_root, base_dir)
    if not target.is_dir():
        return []

    candidates: list[Path] = []
    for entry in sorted(target.iterdir()):
        if (entry.is_dir() and (entry / "manifest.json").is_file()) or (
            entry.is_file() and entry.name.lower().endswith(".kshard.tar.zst")
        ):
            candidates.append(entry)

    summaries: list[dict[str, Any]] = []
    for path in candidates:
        rel_path = str(path.relative_to(base_dir)).replace("\\", "/")
        try:
            bundle = load_shard(path)
            summaries.append(
                {
                    "path": rel_path,
                    "format": "archive" if path.is_file() else "directory",
                    "shard_id": bundle.manifest.shard_id,
                    "version": bundle.manifest.version,
                    "title": bundle.manifest.title,
                    "ontology": bundle.manifest.ontology,
                    "stats": bundle.manifest.stats.model_dump(mode="json"),
                }
            )
        except (ShardValidationError, ValueError, OSError) as exc:
            summaries.append(
                {
                    "path": rel_path,
                    "valid": False,
                    "error": str(exc),
                }
            )
    return summaries


def list_workspace_lora_adapters(
    adapters_root: str = "adapters",
    *,
    base_dir: Path,
) -> list[dict[str, Any]]:
    """Discover compiled, trained, or merged LoRA adapter folders within `base_dir`."""
    target = ensure_within_base(base_dir / adapters_root, base_dir)
    if not target.is_dir():
        return []

    results: list[dict[str, Any]] = []
    for entry in sorted(target.iterdir()):
        if not entry.is_dir():
            continue
        rel_path = str(entry.relative_to(base_dir)).replace("\\", "/")
        record: dict[str, Any] = {"path": rel_path, "name": entry.name}
        found = False
        for meta_name, key in (
            ("adapter_manifest.json", "adapter_manifest"),
            ("merge_manifest.json", "merge_manifest"),
            ("training_metrics.json", "training_metrics"),
        ):
            meta_file = entry / meta_name
            if meta_file.is_file():
                record[key] = json.loads(meta_file.read_text(encoding="utf-8"))
                found = True
        if found:
            results.append(record)
    return results


class KShardMCPServer:
    """Path-sandboxed pure-Python `stdio` MCP server exposing `.kshard` inspection, GraphRAG, and KR interop tools."""

    def __init__(self, workspace_root: Path | str = ".") -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self._embedder = HashingEmbeddingClient()

    def _resolve_in_workspace(self, rel_path: str) -> Path:
        raw = Path(rel_path)
        candidate = raw if raw.is_absolute() else (self.workspace_root / raw)
        return ensure_within_base(candidate, self.workspace_root)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "list_shards":
            root_arg = str(args.get("shards_root", "shards"))
            return list_workspace_shards(root_arg, base_dir=self.workspace_root)

        if name == "inspect_shard":
            if "shard_path" not in args:
                raise ValueError("Missing required argument 'shard_path'.")
            target = self._resolve_in_workspace(str(args["shard_path"]))
            return inspect_shard(target)

        if name == "validate_shard":
            if "shard_path" not in args:
                raise ValueError("Missing required argument 'shard_path'.")
            target = self._resolve_in_workspace(str(args["shard_path"]))
            no_orphans = bool(args.get("no_orphans", True))
            bundle = validate_shard(target, require_no_orphans=no_orphans)
            return {
                "valid": True,
                "shard_id": bundle.manifest.shard_id,
                "version": bundle.manifest.version,
                "ontology": bundle.manifest.ontology,
                "stats": bundle.manifest.stats.model_dump(mode="json"),
                "checksums": bundle.manifest.checksums.model_dump(mode="json", by_alias=True),
            }

        if name == "query_subgraph":
            raw_paths = args.get("shard_paths")
            prompt = str(args.get("prompt") or "").strip()
            if not isinstance(raw_paths, list) or not raw_paths or not prompt:
                raise ValueError("'shard_paths' (non-empty list) and 'prompt' are required.")
            resolved_paths = [self._resolve_in_workspace(str(p)) for p in raw_paths]
            top_k = int(args["top_k"]) if args.get("top_k") is not None else 5
            hops = int(args["hops"]) if args.get("hops") is not None else 2
            max_toks = (
                int(args["max_context_tokens"])
                if args.get("max_context_tokens") is not None
                else 1500
            )
            index = GraphRAGIndex.from_paths(resolved_paths, embedder=self._embedder)
            subgraph = index.retrieve_subgraph(
                prompt,
                top_k=top_k,
                hops=hops,
                max_context_tokens=max_toks,
            )
            return subgraph.model_dump(mode="json")

        if name == "list_eval_probes":
            if "shard_path" not in args:
                raise ValueError("Missing required argument 'shard_path'.")
            target = self._resolve_in_workspace(str(args["shard_path"]))
            bundle = load_shard(target)
            probes = bundle.eval_probes
            if args.get("probe_type") is not None:
                wanted = ProbeType(str(args["probe_type"]))
                probes = [p for p in probes if p.probe_type == wanted]
            limit = int(args["limit"]) if args.get("limit") is not None else 20
            return [p.model_dump(mode="json") for p in probes[: max(1, limit)]]

        if name == "export_kr_layer":
            for req_key in ("shard_path", "output_path"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            shard_target = self._resolve_in_workspace(str(args["shard_path"]))
            out_target = self._resolve_in_workspace(str(args["output_path"]))
            bundle = validate_shard(shard_target)
            kr_layer = kshard_to_kr_layer(bundle)
            sharded = bool(args.get("sharded", False))
            if sharded:
                shard_size = int(args["shard_size"]) if args.get("shard_size") is not None else 100
                dest = export_kr_sharded(
                    kr_layer,
                    out_target,
                    shard_size=shard_size,
                    base_dir=self.workspace_root,
                    overwrite=bool(args.get("overwrite", False)),
                )
            else:
                dest = export_kr_json(kr_layer, out_target, base_dir=self.workspace_root)
            return {
                "layer_id": kr_layer.layer.layer_id,
                "output_path": str(dest.relative_to(self.workspace_root)).replace("\\", "/"),
                "sharded": sharded,
                "entities": len(kr_layer.entities),
                "relations": len(kr_layer.relations),
                "claims": len(kr_layer.claims),
            }

        if name == "import_kr_layer":
            for req_key in ("source_path", "output_dir"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            src_target = self._resolve_in_workspace(str(args["source_path"]))
            out_target = self._resolve_in_workspace(str(args["output_dir"]))
            kr_layer = load_kr_layer_auto(src_target, base_dir=self.workspace_root)
            sid = str(args["shard_id"]) if args.get("shard_id") is not None else None
            t_probes = int(args["target_probes"]) if args.get("target_probes") is not None else 30
            bundle = kr_layer_to_kshard(
                kr_layer,
                out_target,
                shard_id=sid,
                include_flagged=bool(args.get("include_flagged", False)),
                target_eval_probes=t_probes,
                base_dir=self.workspace_root,
            )
            return {
                "shard_id": bundle.manifest.shard_id,
                "output_dir": str(out_target.relative_to(self.workspace_root)).replace("\\", "/"),
                "stats": bundle.manifest.stats.model_dump(mode="json"),
            }

        if name == "list_lora_adapters":
            root_arg = str(args.get("adapters_root", "adapters"))
            return list_workspace_lora_adapters(root_arg, base_dir=self.workspace_root)

        if name == "diff_shards":
            for req_key in ("left_path", "right_path"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            left_target = self._resolve_in_workspace(str(args["left_path"]))
            right_target = self._resolve_in_workspace(str(args["right_path"]))
            min_delta = (
                float(args["min_confidence_delta"])
                if args.get("min_confidence_delta") is not None
                else 0.05
            )
            diff_rep = diff_shards(left_target, right_target, min_confidence_delta=min_delta)
            return diff_rep.model_dump(mode="json")

        if name == "compose_shards":
            for req_key in ("shard_paths", "output_dir", "shard_id"):
                if req_key not in args:
                    raise ValueError(f"Missing required argument {req_key!r}.")
            raw_paths = args["shard_paths"]
            if not isinstance(raw_paths, list) or len(raw_paths) < 2:
                raise ValueError("'shard_paths' must contain at least 2 shard paths.")
            resolved_shards = [self._resolve_in_workspace(str(p)) for p in raw_paths]
            out_target = self._resolve_in_workspace(str(args["output_dir"]))
            comp_mode = ShardComposeMode(str(args.get("mode") or "union"))
            t_probes = int(args["target_probes"]) if args.get("target_probes") is not None else 50
            title_opt = str(args["title"]) if args.get("title") is not None else None
            domain_opt = str(args["domain"]) if args.get("domain") is not None else None
            composed = compose_shards(
                resolved_shards,
                out_target,
                shard_id=str(args["shard_id"]),
                title=title_opt,
                domain=domain_opt,
                mode=comp_mode,
                target_eval_probes=t_probes,
                base_dir=self.workspace_root,
            )
            return {
                "shard_id": composed.manifest.shard_id,
                "mode": comp_mode.value,
                "output_dir": str(out_target.relative_to(self.workspace_root)).replace("\\", "/"),
                "stats": composed.manifest.stats.model_dump(mode="json"),
            }

        raise KeyError(name)

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "kshard://ontology/core-systems-v1":
            payload: Any = {
                "spec_version": SPEC_VERSION,
                "ontology": CORE_SYSTEMS_ONTOLOGY_ID,
                "node_types": [nt.value for nt in NodeType],
                "relation_types": {rt.value: RELATION_MEANINGS[rt] for rt in RelationType},
            }
        elif uri == "kshard://workspace/shards":
            payload = list_workspace_shards("shards", base_dir=self.workspace_root)
        elif uri == "kshard://workspace/adapters":
            payload = list_workspace_lora_adapters("adapters", base_dir=self.workspace_root)
        else:
            raise KeyError(uri)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, indent=2),
                }
            ]
        }

    def _get_prompt(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "shard_grounded_systems_answer":
            shard_path = str(args.get("shard_path", "shards/systems.rust-async.kshard.tar.zst"))
            question = str(args.get("question", "Explain the core mechanism interactions."))
            text = (
                f"Call `query_subgraph` with `shard_paths=['{shard_path}']` and `prompt={question!r}`. "
                "Ground your answer strictly in the returned `[KNOWLEDGE SHARD]` entities and consensus edges."
            )
            return {
                "description": "Zero-training 2-hop .kshard GraphRAG retrieval and grounded answering workflow.",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        if name == "shard_portability_audit":
            shard_path = str(args.get("shard_path", "shards/systems.linux-ebpf.kshard.tar.zst"))
            text = (
                f"Call `validate_shard` (`no_orphans=true`) and `inspect_shard` on `{shard_path}`, "
                "review probe coverage across `single_hop`, `multi_hop`, and `reverse_direction` via "
                "`list_eval_probes`, and optionally export a KnowledgeReduce v1.6.1 layer with `export_kr_layer`."
            )
            return {
                "description": ".kshard bundle integrity, probe coverage, and KnowledgeReduce export workflow.",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        raise KeyError(name)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 request or notification object."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            req_id = message.get("id") if isinstance(message, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid Request: expected JSON-RPC 2.0 object.")

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method string.")

        params = message.get("params")
        if params is None:
            params_dict: dict[str, Any] = {}
        elif isinstance(params, dict):
            params_dict = params
        else:
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object.")

        if not has_id:
            return None

        if method == "initialize":
            client_ver = str(params_dict.get("protocolVersion") or DEFAULT_MCP_PROTOCOL_VERSION)
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": client_ver,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                        "prompts": {},
                    },
                    "serverInfo": {
                        "name": "kshard",
                        "version": __version__,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": MCP_TOOLS_SCHEMA})

        if method == "tools/call":
            tool_name = params_dict.get("name")
            tool_args = params_dict.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(tool_args, dict):
                return _jsonrpc_error(
                    req_id, -32602, "Invalid params for tools/call: expected name and arguments."
                )
            known_names = {t["name"] for t in MCP_TOOLS_SCHEMA}
            if tool_name not in known_names:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}.")
            try:
                output = self._dispatch_tool(tool_name, tool_args)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(output, indent=2, default=str),
                            }
                        ],
                        "isError": False,
                    },
                )
            except (
                ShardValidationError,
                KRShardFormatError,
                ValidationError,
                ValueError,
                OSError,
            ) as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                )

        if method == "resources/list":
            return _jsonrpc_result(req_id, {"resources": MCP_RESOURCES})

        if method == "resources/read":
            uri = params_dict.get("uri")
            if not isinstance(uri, str):
                return _jsonrpc_error(req_id, -32602, "Missing 'uri' string in resources/read.")
            try:
                return _jsonrpc_result(req_id, self._read_resource(uri))
            except KeyError:
                return _jsonrpc_error(req_id, -32602, f"Unknown resource URI: {uri!r}.")
            except (ValueError, OSError) as exc:
                return _jsonrpc_error(req_id, -32603, str(exc))

        if method == "prompts/list":
            return _jsonrpc_result(req_id, {"prompts": MCP_PROMPTS})

        if method == "prompts/get":
            prompt_name = params_dict.get("name")
            prompt_args = params_dict.get("arguments") or {}
            if not isinstance(prompt_name, str) or not isinstance(prompt_args, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params for prompts/get.")
            try:
                return _jsonrpc_result(req_id, self._get_prompt(prompt_name, prompt_args))
            except KeyError:
                return _jsonrpc_error(req_id, -32602, f"Unknown prompt: {prompt_name!r}.")

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}.")

    def serve_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """Serve newline-delimited MCP JSON-RPC 2.0 messages over stdio."""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout

        for raw_line in reader:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                err_resp = _jsonrpc_error(None, -32700, f"Parse error: {exc.msg}")
                writer.write(json.dumps(err_resp) + "\n")
                writer.flush()
                continue

            if isinstance(parsed, list):
                if not parsed:
                    writer.write(
                        json.dumps(_jsonrpc_error(None, -32600, "Invalid empty batch.")) + "\n"
                    )
                    writer.flush()
                    continue
                batch_out = [
                    resp for item in parsed if (resp := self.handle_message(item)) is not None
                ]
                if batch_out:
                    writer.write(json.dumps(batch_out) + "\n")
                    writer.flush()
            else:
                response = self.handle_message(parsed)
                if response is not None:
                    writer.write(json.dumps(response) + "\n")
                    writer.flush()

"""Zero-dependency workspace-sandboxed JSON-RPC 2.0 stdio MCP server for kshard."""

from kshard.mcp.server import (
    DEFAULT_MCP_PROTOCOL_VERSION,
    MCP_PROMPTS,
    MCP_RESOURCES,
    MCP_TOOLS_SCHEMA,
    KShardMCPServer,
    list_workspace_lora_adapters,
    list_workspace_shards,
)

__all__ = [
    "DEFAULT_MCP_PROTOCOL_VERSION",
    "MCP_PROMPTS",
    "MCP_RESOURCES",
    "MCP_TOOLS_SCHEMA",
    "KShardMCPServer",
    "list_workspace_lora_adapters",
    "list_workspace_shards",
]

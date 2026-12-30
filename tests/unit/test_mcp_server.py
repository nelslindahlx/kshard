"""Unit tests for the zero-dependency workspace-sandboxed JSON-RPC 2.0 `stdio` MCP server and stratified probe sampling."""

from __future__ import annotations

import io
import json
from pathlib import Path

from typer.testing import CliRunner

from kshard import __version__
from kshard.cli import app
from kshard.container import pack_shard
from kshard.eval.runner import _select_stratified_probes
from kshard.mcp import KShardMCPServer
from kshard.models import ProbeType
from tests.unit.test_container import _build_ten_node_fixture


def test_stratified_probe_selection_covers_all_three_probe_types(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    bundle = _build_ten_node_fixture(shard_dir)
    # Duplicate probes so single_hop comes first as a block, matching eval_gen output ordering
    ordered = (
        [p for p in bundle.eval_probes if p.probe_type == ProbeType.SINGLE_HOP] * 4
        + [p for p in bundle.eval_probes if p.probe_type == ProbeType.MULTI_HOP] * 4
        + [p for p in bundle.eval_probes if p.probe_type == ProbeType.REVERSE_DIRECTION] * 4
    )
    sampled = _select_stratified_probes(ordered, 3)
    assert {p.probe_type for p in sampled} == {
        ProbeType.SINGLE_HOP,
        ProbeType.MULTI_HOP,
        ProbeType.REVERSE_DIRECTION,
    }


def test_mcp_server_tools_resources_prompts_and_workspace_sandboxing(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    shard_path = shards_dir / "systems.linux-ebpf.kshard"
    _build_ten_node_fixture(shard_path)
    pack_shard(shard_path, shards_dir / "systems.linux-ebpf.kshard.tar.zst")

    adapter_dir = tmp_path / "adapters" / "smoke_lora"
    adapter_dir.mkdir(parents=True)
    (adapter_dir / "adapter_manifest.json").write_text(
        json.dumps({"backend": "peft", "base_model": "Qwen/Qwen2.5-3B-Instruct"}),
        encoding="utf-8",
    )

    server = KShardMCPServer(workspace_root=tmp_path)

    # 1. initialize, notification, ping, tools/list
    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["version"] == __version__

    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert tools_resp is not None
    assert len(tools_resp["result"]["tools"]) == 10

    def _call_tool(name: str, arguments: dict[str, object]) -> tuple[bool, object]:
        res = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert res is not None
        result = res["result"]
        text = result["content"][0]["text"]
        if result["isError"]:
            return True, text
        return False, json.loads(text)

    # 2. All 8 MCP tools
    err, listed = _call_tool("list_shards", {})
    assert not err and isinstance(listed, list) and len(listed) == 2

    err, inspected = _call_tool(
        "inspect_shard", {"shard_path": "shards/systems.linux-ebpf.kshard.tar.zst"}
    )
    assert not err and isinstance(inspected, dict) and inspected["shard_id"] == "systems.linux-ebpf"

    err, validated = _call_tool(
        "validate_shard",
        {"shard_path": "shards/systems.linux-ebpf.kshard", "no_orphans": True},
    )
    assert not err and isinstance(validated, dict) and validated["valid"] is True

    err, subgraph = _call_tool(
        "query_subgraph",
        {
            "shard_paths": ["shards/systems.linux-ebpf.kshard.tar.zst"],
            "prompt": "How does XDP bypass sk_buff in the NIC driver?",
            "top_k": 2,
            "hops": 2,
        },
    )
    assert not err and isinstance(subgraph, dict)
    assert "[KNOWLEDGE SHARD: systems.linux-ebpf]" in subgraph["context_block"]

    err, probes = _call_tool(
        "list_eval_probes",
        {"shard_path": "shards/systems.linux-ebpf.kshard", "probe_type": "multi_hop"},
    )
    assert not err and isinstance(probes, list) and len(probes) == 1

    err, kr_out = _call_tool(
        "export_kr_layer",
        {
            "shard_path": "shards/systems.linux-ebpf.kshard",
            "output_path": "work/ebpf_kr.json",
        },
    )
    assert not err and isinstance(kr_out, dict) and kr_out["entities"] == 10

    err, imported = _call_tool(
        "import_kr_layer",
        {
            "source_path": "work/ebpf_kr.json",
            "output_dir": "shards/reimported.kshard",
            "target_probes": 6,
        },
    )
    assert not err and isinstance(imported, dict) and imported["stats"]["nodes"] == 10

    err, adapters = _call_tool("list_lora_adapters", {})
    assert not err and isinstance(adapters, list) and len(adapters) == 1

    err, diff_out = _call_tool(
        "diff_shards",
        {
            "left_path": "shards/systems.linux-ebpf.kshard",
            "right_path": "shards/reimported.kshard",
        },
    )
    assert not err and isinstance(diff_out, dict) and len(diff_out["shared_nodes"]) == 10

    err, comp_out = _call_tool(
        "compose_shards",
        {
            "shard_paths": [
                "shards/systems.linux-ebpf.kshard",
                "shards/reimported.kshard",
            ],
            "output_dir": "shards/composed_union.kshard",
            "shard_id": "systems.composed-union",
            "mode": "union",
            "target_probes": 6,
        },
    )
    assert not err and isinstance(comp_out, dict) and comp_out["stats"]["nodes"] == 10

    # 3. Path traversal escape outside workspace_root fails closed (`isError: True`)
    is_err, err_msg = _call_tool("inspect_shard", {"shard_path": "../../outside.kshard"})
    assert is_err is True and "Path traversal blocked" in str(err_msg)

    # 4. Resources & Prompts
    res_list = server.handle_message({"jsonrpc": "2.0", "id": 10, "method": "resources/list"})
    assert res_list is not None and len(res_list["result"]["resources"]) == 3

    for uri in (
        "kshard://ontology/core-systems-v1",
        "kshard://workspace/shards",
        "kshard://workspace/adapters",
    ):
        r_read = server.handle_message(
            {"jsonrpc": "2.0", "id": 11, "method": "resources/read", "params": {"uri": uri}}
        )
        assert r_read is not None and "contents" in r_read["result"]

    pr_list = server.handle_message({"jsonrpc": "2.0", "id": 12, "method": "prompts/list"})
    assert pr_list is not None and len(pr_list["result"]["prompts"]) == 2
    for pname in ("shard_grounded_systems_answer", "shard_portability_audit"):
        p_get = server.handle_message(
            {"jsonrpc": "2.0", "id": 13, "method": "prompts/get", "params": {"name": pname}}
        )
        assert p_get is not None and "messages" in p_get["result"]

    # 5. serve_stdio stream batch + parse error + CLI invocation
    in_buf = io.StringIO(
        "{malformed\n"
        "[]\n"
        + json.dumps(
            [
                {"jsonrpc": "2.0", "id": 21, "method": "ping"},
                {"jsonrpc": "2.0", "id": 22, "method": "unknown_method"},
            ]
        )
        + "\n"
    )
    out_buf = io.StringIO()
    server.serve_stdio(in_stream=in_buf, out_stream=out_buf)
    out_lines = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert out_lines[0]["error"]["code"] == -32700
    assert out_lines[1]["error"]["code"] == -32600
    assert len(out_lines[2]) == 2

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        ["mcp", "--workspace-root", str(tmp_path)],
        input='{"jsonrpc":"2.0","id":1,"method":"ping"}\n',
    )
    assert cli_res.exit_code == 0
    assert '"result": {}' in cli_res.stdout or '"result":{}' in cli_res.stdout

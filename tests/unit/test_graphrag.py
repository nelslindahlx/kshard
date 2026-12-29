"""Milestone 3 unit & CLI tests for Mode A 2-hop GraphRAG pickup."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from kshard.cli import app
from kshard.llm_client import HashingEmbeddingClient, MockLLMClient
from kshard.pickup.graphrag import GraphRAGIndex
from tests.unit.test_container import _build_ten_node_fixture


def test_two_hop_bidirectional_traversal_and_token_budget(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    _build_ten_node_fixture(shard_dir)

    index = GraphRAGIndex.from_paths([shard_dir], embedder=HashingEmbeddingClient())

    # Forward 2-hop query starting near XDP -> NIC Driver -> sk_buff
    forward = index.retrieve_subgraph(
        "How does XDP eXpress Data Path bypass sk_buff allocation in the NIC driver?",
        top_k=2,
        hops=2,
        max_context_tokens=1500,
    )
    assert "[KNOWLEDGE SHARD: systems.linux-ebpf]" in forward.context_block
    assert "xdp" in forward.included_node_ids
    assert "nic_driver" in forward.included_node_ids
    assert "sk_buff" in forward.included_node_ids
    assert "--[EXECUTES_IN]-->" in forward.context_block
    assert "--[BYPASSES]-->" in forward.context_block

    # Reverse 2-hop query starting from Unbounded Loop -> eBPF Verifier -> eBPF JIT Compiler
    reverse = index.retrieve_subgraph(
        "Unbounded Loop non-terminating kernel loop hazard",
        top_k=1,
        hops=2,
        max_context_tokens=1500,
    )
    assert "unbounded_loop" in reverse.seed_node_ids
    assert "ebpf_verifier" in reverse.included_node_ids
    assert "ebpf_jit" in reverse.included_node_ids

    # Tight token budget cap still emits valid header + seed context within limit
    tight = index.retrieve_subgraph("XDP", top_k=2, hops=2, max_context_tokens=60)
    assert tight.approx_tokens <= 80
    assert "[KNOWLEDGE SHARD: systems.linux-ebpf]" in tight.context_block

    # End-to-end query call injects shard block into system prompt
    resp = index.query(
        "Why does XDP avoid sk_buff overhead?",
        chat_client=MockLLMClient(),
        model_id="qwen2.5:3b-instruct",
        top_k=3,
        hops=2,
    )
    assert "Grounded in shard context:" in resp.answer


def test_cli_query_command_with_mock_backend(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    _build_ten_node_fixture(shard_dir)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "query",
            "--shard",
            str(shard_dir),
            "--model",
            "qwen2.5:3b-instruct",
            "--prompt",
            "What hazard does the eBPF Verifier prevent?",
            "--show-context",
            "--mock",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "[KNOWLEDGE SHARD: systems.linux-ebpf]" in res.stdout
    assert "Grounded in shard context:" in res.stdout

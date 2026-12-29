#!/usr/bin/env python3
"""Offline Mode A 2-hop GraphRAG demonstration on a temporary `.kshard` bundle."""

from __future__ import annotations

import tempfile
from pathlib import Path

from kshard.container import write_shard_directory
from kshard.llm_client import HashingEmbeddingClient, MockLLMClient
from kshard.models import EvalProbe, ProbeType, ShardEdge, ShardNode, SourceEntry
from kshard.ontology import NodeType, RelationType
from kshard.pickup.graphrag import GraphRAGIndex


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_str:
        shard_dir = Path(tmp_str) / "systems.demo.kshard"
        nodes = [
            ShardNode(
                id="future_trait",
                type=NodeType.API,
                label="Future Trait",
                aliases=["std::future::Future"],
                summary="Core Rust asynchronous computation trait driven by explicit polling.",
            ),
            ShardNode(
                id="poll_method",
                type=NodeType.MECHANISM,
                label="Poll State Machine",
                aliases=["Future::poll"],
                summary="Advances an async state machine returning Poll::Ready or Poll::Pending.",
            ),
            ShardNode(
                id="waker",
                type=NodeType.MECHANISM,
                label="Waker",
                aliases=["std::task::Waker"],
                summary="Handle notifying the async executor when a pending resource is ready.",
            ),
        ]
        edges = [
            ShardEdge(
                id="edge_0001",
                src="future_trait",
                rel=RelationType.USES,
                dst="poll_method",
                confidence=0.96,
                consensus_count=2,
                sources=["qwen3.5:9b", "qwen2.5:7b"],
                evidence="Future implementations expose poll(Pin<&mut Self>, &mut Context).",
            ),
            ShardEdge(
                id="edge_0002",
                src="poll_method",
                rel=RelationType.DEPENDS_ON,
                dst="waker",
                confidence=0.95,
                consensus_count=2,
                sources=["qwen3.5:9b", "qwen2.5:7b"],
                evidence="Returning Poll::Pending requires registering a Waker to avoid lost wakeups.",
            ),
        ]
        probes = [
            EvalProbe(
                id="eval_0001",
                probe_type=ProbeType.MULTI_HOP,
                hops=2,
                path=["future_trait", "USES", "poll_method", "DEPENDS_ON", "waker"],
                question="How does a pending Rust Future notify an executor to poll it again?",
                reference_answer="Future::poll registers a Waker from the task Context before returning Poll::Pending.",
                required_concepts=["Poll", "Waker"],
            )
        ]
        write_shard_directory(
            shard_dir,
            shard_id="systems.demo",
            title="Rust Async Demo Shard",
            domain="coding-systems",
            sources=[SourceEntry(model_id="qwen3.5:9b", quantization="Q4_K_M", role="extractor")],
            nodes=nodes,
            edges=edges,
            eval_probes=probes,
        )

        index = GraphRAGIndex.from_paths([shard_dir], embedder=HashingEmbeddingClient())
        result = index.query(
            "How does Future::poll avoid lost wakeups?",
            chat_client=MockLLMClient(),
            model_id="qwen2.5:3b-instruct",
            top_k=2,
            hops=2,
        )
        assert "[KNOWLEDGE SHARD: systems.demo]" in result.subgraph.context_block
        print(f"[GraphRAG Demo] Retrieved {len(result.subgraph.included_edge_ids)} edges.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

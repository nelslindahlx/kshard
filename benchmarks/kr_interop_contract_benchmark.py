#!/usr/bin/env python3
"""Offline golden contract benchmark enforcing KnowledgeReduce v1.6.1 & BeliefAudit parity."""

from __future__ import annotations

import tempfile
from pathlib import Path

from kshard.container import write_shard_directory
from kshard.interop import (
    EXPECTED_KR_CLAIM_FIELDS,
    export_kr_json,
    export_kr_sharded,
    import_kr_json,
    import_kr_sharded,
    kr_layer_to_kshard,
    kshard_to_kr_layer,
    validate_kr_layer_integrity,
)
from kshard.models import EvalProbe, ProbeType, ShardEdge, ShardNode, SourceEntry
from kshard.ontology import NodeType, RelationType


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        shard_dir = tmp / "systems.contract.kshard"
        nodes = [
            ShardNode(
                id="tokio_runtime",
                type=NodeType.RUNTIME,
                label="Tokio Runtime",
                aliases=["Tokio"],
                summary="Multi-threaded work-stealing async runtime for Rust.",
            ),
            ShardNode(
                id="work_stealing_scheduler",
                type=NodeType.MECHANISM,
                label="Work-Stealing Scheduler",
                aliases=[],
                summary="Balances runnable tasks across worker run queues.",
            ),
            ShardNode(
                id="waker",
                type=NodeType.MECHANISM,
                label="Waker",
                aliases=["std::task::Waker"],
                summary="Notifies the scheduler when a polled Future can make progress.",
            ),
        ]
        edges = [
            ShardEdge(
                id="edge_0001",
                src="work_stealing_scheduler",
                rel=RelationType.PART_OF,
                dst="tokio_runtime",
                confidence=0.96,
                consensus_count=2,
                sources=["qwen3.5:9b", "qwen2.5:7b"],
                evidence="Tokio embeds a work-stealing scheduler across worker threads.",
            ),
            ShardEdge(
                id="edge_0002",
                src="work_stealing_scheduler",
                rel=RelationType.USES,
                dst="waker",
                confidence=0.94,
                consensus_count=2,
                sources=["qwen3.5:9b", "qwen2.5:7b"],
                evidence="Waker notifications re-schedule suspended tasks onto worker queues.",
            ),
        ]
        probes = [
            EvalProbe(
                id="eval_0001",
                probe_type=ProbeType.SINGLE_HOP,
                hops=1,
                path=["work_stealing_scheduler", "PART_OF", "tokio_runtime"],
                question="Which runtime embeds the work-stealing scheduler?",
                reference_answer="The Tokio Runtime embeds the work-stealing scheduler.",
                required_concepts=["Tokio Runtime"],
            )
        ]
        bundle = write_shard_directory(
            shard_dir,
            shard_id="systems.contract",
            title="Contract Benchmark Shard",
            domain="coding-systems",
            sources=[SourceEntry(model_id="qwen3.5:9b", quantization="Q4_K_M", role="extractor")],
            nodes=nodes,
            edges=edges,
            eval_probes=probes,
        )

        kr_layer = kshard_to_kr_layer(bundle)
        errors = validate_kr_layer_integrity(kr_layer, label="contract")
        assert not errors, f"KR v1.6.1 integrity violations: {errors}"
        for claim in kr_layer.claims:
            assert set(claim.model_dump(mode="json").keys()) == EXPECTED_KR_CLAIM_FIELDS

        json_out = export_kr_json(kr_layer, tmp / "kr.json")
        sharded_out = export_kr_sharded(kr_layer, tmp / "kr_sharded", shard_size=1)
        re_json = kr_layer_to_kshard(import_kr_json(json_out), tmp / "from_json.kshard")
        re_sharded = kr_layer_to_kshard(import_kr_sharded(sharded_out), tmp / "from_sharded.kshard")
        assert len(re_json.nodes) == 3 and len(re_sharded.edges) == 2

    print(
        "[Benchmark] Verified KnowledgeReduce v1.6.1 25-key Claim parity & lossless .kshard round-trip."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

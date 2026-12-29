"""Unit tests for the `core-systems-v1` ontology and Pydantic model constraints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kshard.models import EvalProbe, ProbeType, ShardEdge, ShardNode
from kshard.ontology import (
    CORE_SYSTEMS_ONTOLOGY_ID,
    RELATION_MEANINGS,
    NodeType,
    RelationType,
    format_ontology_prompt_guide,
    to_snake_case_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_core_systems_v1_enum_completeness_and_schema_parity() -> None:
    assert len(NodeType) == 8
    assert len(RelationType) == 16
    assert set(RELATION_MEANINGS.keys()) == set(RelationType)

    node_schema = json.loads((REPO_ROOT / "schemas" / "node.schema.json").read_text("utf-8"))
    edge_schema = json.loads((REPO_ROOT / "schemas" / "edge.schema.json").read_text("utf-8"))
    assert set(node_schema["properties"]["type"]["enum"]) == {nt.value for nt in NodeType}
    assert set(edge_schema["properties"]["rel"]["enum"]) == {rt.value for rt in RelationType}

    guide = format_ontology_prompt_guide()
    assert CORE_SYSTEMS_ONTOLOGY_ID in guide
    assert "PREVENTS" in guide
    assert "Mechanism" in guide


def test_to_snake_case_id_normalization() -> None:
    assert to_snake_case_id("eBPF Verifier") == "ebpf_verifier"
    assert to_snake_case_id("XDP (eXpress Data Path)") == "xdp"
    assert to_snake_case_id("CO-RE (Compile Once - Run Everywhere)") == "co_re"
    assert to_snake_case_id("0-Copy Buffer") == "n_0_copy_buffer"
    with pytest.raises(ValueError, match="Cannot derive snake_case"):
        to_snake_case_id("   ---   ")


def test_strict_models_reject_extra_fields_self_loops_and_bad_paths() -> None:
    with pytest.raises(ValidationError):
        ShardNode.model_validate(
            {
                "id": "ebpf_verifier",
                "type": "Mechanism",
                "label": "eBPF Verifier",
                "aliases": [],
                "summary": "Kernel static analyzer.",
                "unexpected": True,
            }
        )

    with pytest.raises(ValidationError, match="Self-loop"):
        ShardEdge(
            id="edge_1",
            src="xdp",
            rel=RelationType.DEPENDS_ON,
            dst="xdp",
            confidence=0.9,
            consensus_count=2,
            sources=["qwen3.5:9b"],
            evidence="Invalid self-loop.",
        )

    probe = EvalProbe(
        id="eval_0001",
        probe_type=ProbeType.MULTI_HOP,
        hops=2,
        path=["xdp", "EXECUTES_IN", "nic_driver", "BYPASSES", "sk_buff_allocation"],
        question="Why does XDP achieve lower latency?",
        reference_answer="It executes in the NIC driver and bypasses sk_buff allocation.",
        required_concepts=["NIC driver", "sk_buff"],
    )
    assert probe.hops == 2

    with pytest.raises(ValidationError, match="Invalid predicate"):
        EvalProbe(
            id="eval_bad",
            probe_type=ProbeType.SINGLE_HOP,
            hops=1,
            path=["xdp", "INVENTED_PREDICATE", "nic_driver"],
            question="Q",
            reference_answer="A",
            required_concepts=["xdp"],
        )

    with pytest.raises(ValidationError, match="single_hop probes must have hops == 1"):
        EvalProbe(
            id="eval_bad_hops",
            probe_type=ProbeType.SINGLE_HOP,
            hops=2,
            path=["xdp", "EXECUTES_IN", "nic_driver", "BYPASSES", "sk_buff"],
            question="Q",
            reference_answer="A",
            required_concepts=["xdp"],
        )

"""Unit tests for shard algebra (`diff_shards`, `compose_shards`) and `HFSubprocessEmbeddingClient`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

import kshard.llm_client as llm_mod
from kshard.cli import app
from kshard.compose import (
    ShardComposeMode,
    compose_shards,
    diff_shards,
    render_shard_diff_markdown,
)
from kshard.container import validate_shard, write_shard_directory
from kshard.llm_client import HFSubprocessEmbeddingClient, OllamaEmbeddingClient
from kshard.models import EvalProbe, ProbeType, ShardEdge, ShardNode, SourceEntry
from kshard.ontology import CORE_SYSTEMS_ONTOLOGY_ID, NodeType, RelationType
from tests.unit.test_container import _build_ten_node_fixture


def _build_second_overlapping_fixture(target_dir: Path) -> None:
    """Build a second 5-node shard overlapping on `ebpf_verifier`, `xdp`, `ebpf`, `unbounded_loop`."""
    nodes = [
        ShardNode(
            id="ebpf_verifier",
            type=NodeType.MECHANISM,
            label="eBPF Verifier",
            aliases=["kernel bpf verifier"],
            summary="Static analyzer enforcing termination, memory bounds, and helper type safety.",
        ),
        ShardNode(
            id="xdp",
            type=NodeType.MECHANISM,
            label="XDP",
            aliases=["eXpress Data Path"],
            summary="Early packet-processing hook in the NIC driver path.",
        ),
        ShardNode(
            id="ebpf",
            type=NodeType.RUNTIME,
            label="eBPF",
            summary="In-kernel sandboxed virtual machine runtime.",
        ),
        ShardNode(
            id="unbounded_loop",
            type=NodeType.ERROR_MODE,
            label="Unbounded Loop",
            summary="Control-flow cycle without a statically provable upper bound.",
        ),
        ShardNode(
            id="bpf_kprobe",
            type=NodeType.MECHANISM,
            label="BPF Kprobe",
            summary="Dynamic kernel function entry instrumentation hook.",
        ),
    ]
    edges = [
        # Shared edge with shifted confidence (0.96 -> 0.84, delta -0.12)
        ShardEdge(
            id="edge_0001",
            src="ebpf_verifier",
            rel=RelationType.PREVENTS,
            dst="unbounded_loop",
            confidence=0.84,
            consensus_count=2,
            sources=["qwen3.5:9b", "llama3:8b"],
            evidence="Verifier rejects unbounded loops lacking bounded convergence.",
        ),
        # Added node + edge
        ShardEdge(
            id="edge_0002",
            src="xdp",
            rel=RelationType.USES,
            dst="bpf_kprobe",
            confidence=0.91,
            consensus_count=2,
            sources=["qwen3.5:9b", "llama3:8b"],
            evidence="XDP diagnostics pair with dynamic BPF kprobe tracing.",
        ),
        # Predicate conflict on (xdp, ebpf): fixture 1 has USES, fixture 2 has DEPENDS_ON
        ShardEdge(
            id="edge_0003",
            src="xdp",
            rel=RelationType.DEPENDS_ON,
            dst="ebpf",
            confidence=0.93,
            consensus_count=2,
            sources=["qwen3.5:9b", "llama3:8b"],
            evidence="XDP execution depends on the in-kernel eBPF runtime.",
        ),
    ]
    probes = [
        EvalProbe(
            id="eval_0001",
            probe_type=ProbeType.SINGLE_HOP,
            hops=1,
            path=["xdp", "USES", "bpf_kprobe"],
            question="Which dynamic kernel hook pairs with XDP diagnostics?",
            reference_answer="XDP diagnostics pair with BPF Kprobe hooks.",
            required_concepts=["BPF Kprobe"],
        )
    ]
    write_shard_directory(
        target_dir,
        shard_id="systems.ebpf-observability",
        title="Linux eBPF Observability",
        domain="coding-systems",
        ontology=CORE_SYSTEMS_ONTOLOGY_ID,
        sources=[
            SourceEntry(model_id="qwen3.5:9b", quantization="Q4_K_M", role="extractor"),
            SourceEntry(model_id="llama3:8b", quantization="Q4_K_M", role="extractor"),
        ],
        nodes=nodes,
        edges=edges,
        eval_probes=probes,
        require_no_orphans=True,
    )


def test_diff_and_compose_shards_union_intersection_difference_and_cli(tmp_path: Path) -> None:
    s1 = tmp_path / "s1.kshard"
    s2 = tmp_path / "s2.kshard"
    _build_ten_node_fixture(s1)
    _build_second_overlapping_fixture(s2)

    diff = diff_shards(s1, s2, min_confidence_delta=0.05)
    assert "bpf_kprobe" in diff.added_nodes
    assert "sk_buff" in diff.removed_nodes
    assert diff.shared_edge_count == 1
    assert len(diff.confidence_shifts) == 1
    assert diff.confidence_shifts[0]["delta"] == pytest.approx(-0.12)
    assert len(diff.predicate_conflicts) == 1
    assert diff.predicate_conflicts[0].src == "xdp"
    md = render_shard_diff_markdown(diff)
    assert "Predicate Conflicts" in md and "Added Nodes" in md and "Removed Nodes" in md

    # Union, Intersection, Difference
    u_bundle = compose_shards(
        [s1, s2],
        tmp_path / "union.kshard",
        shard_id="systems.ebpf-union",
        mode=ShardComposeMode.UNION,
        target_eval_probes=9,
    )
    assert u_bundle.manifest.stats.nodes == 11
    assert (
        validate_shard(tmp_path / "union.kshard", require_no_orphans=True).manifest.stats.edges
        == 11
    )

    i_bundle = compose_shards(
        [s1, s2],
        tmp_path / "inter.kshard",
        shard_id="systems.ebpf-inter",
        mode=ShardComposeMode.INTERSECTION,
        target_eval_probes=3,
    )
    assert i_bundle.manifest.stats.edges == 1
    assert i_bundle.manifest.stats.nodes == 2  # orphan-free!

    d_bundle = compose_shards(
        [s1, s2],
        tmp_path / "diff.kshard",
        shard_id="systems.ebpf-diff",
        mode=ShardComposeMode.DIFFERENCE,
        target_eval_probes=6,
    )
    assert d_bundle.manifest.stats.edges == 8

    with pytest.raises(ValueError, match="at least 2"):
        compose_shards([s1], tmp_path / "fail1.kshard", shard_id="systems.fail")

    with pytest.raises(ValueError, match="zero surviving edges"):
        compose_shards(
            [s1, s1],
            tmp_path / "fail2.kshard",
            shard_id="systems.fail",
            mode=ShardComposeMode.DIFFERENCE,
        )

    # CLI `kshard diff` and `kshard compose`
    runner = CliRunner()
    diff_md_file = tmp_path / "diff_report.md"
    res_diff = runner.invoke(app, ["diff", str(s1), str(s2), "--out", str(diff_md_file)])
    assert res_diff.exit_code == 0, res_diff.output
    assert diff_md_file.is_file()

    res_diff_json = runner.invoke(app, ["diff", str(s1), str(s2), "--json"])
    assert res_diff_json.exit_code == 0
    assert json.loads(res_diff_json.stdout)["shared_edge_count"] == 1

    cli_comp_dir = tmp_path / "cli_union.kshard"
    res_comp = runner.invoke(
        app,
        [
            "compose",
            "--shards",
            str(s1),
            "--shards",
            str(s2),
            "--shard-id",
            "systems.cli-union",
            "--mode",
            "union",
            "--target-probes",
            "6",
            "--out",
            str(cli_comp_dir),
        ],
    )
    assert res_comp.exit_code == 0, res_comp.output
    assert validate_shard(cli_comp_dir, require_no_orphans=True).manifest.stats.nodes == 11


def test_hf_subprocess_embedder_and_ollama_native_embed_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_embed_worker = tmp_path / "fake_embed_hf_local.py"
    fake_embed_worker.write_text(
        "import hashlib, json, sys\n"
        "sys.stdout.write(json.dumps({'ready': True, 'model': 'BAAI/bge-small-en-v1.5', 'device': 'cpu'}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('cmd') == 'quit': break\n"
        "    vecs = []\n"
        "    for t in req.get('texts', []):\n"
        "        d = hashlib.sha256(t.encode('utf-8')).digest()\n"
        "        vecs.append([float(b) / 255.0 for b in d[:16]])\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'embeddings': vecs}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(llm_mod, "_locate_embed_hf_script", lambda: fake_embed_worker)

    client = HFSubprocessEmbeddingClient(
        "BAAI/bge-small-en-v1.5",
        batch_size=4,
        python_bin=Path(sys.executable),
    )
    try:
        empty = client.embed_texts([])
        assert empty.shape == (0, 384)
        vecs = client.embed_texts(["Tokio work-stealing scheduler", "Linux eBPF verifier"])
        assert vecs.shape == (2, 16)
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)
    finally:
        client.close()

    # Test OllamaEmbeddingClient 404 -> /api/embed native fallback
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/embeddings":
            return httpx.Response(404, json={"error": "not found"})
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        n = len(body["input"])
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0, 0.0] for _ in range(n)]})

    transport = httpx.MockTransport(_mock_handler)
    with httpx.Client(transport=transport) as http_client:
        ollama_emb = OllamaEmbeddingClient(
            "nomic-embed-text",
            base_url="http://localhost:11434/v1",
            http_client=http_client,
        )
        out = ollama_emb.embed_texts(["a", "b"])
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out[0], np.asarray([0.6, 0.8, 0.0], dtype=np.float32), atol=1e-5)

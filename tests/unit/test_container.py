"""Milestone 1 acceptance & negative tests for `.kshard` containers and CLI commands."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
import zstandard as zstd
from typer.testing import CliRunner

from kshard.cli import app
from kshard.container import (
    ShardValidationError,
    inspect_shard,
    load_shard,
    pack_shard,
    unpack_shard,
    validate_shard,
    write_shard_directory,
)
from kshard.models import EvalProbe, ProbeType, ShardBundle, ShardEdge, ShardNode, SourceEntry
from kshard.ontology import NodeType, RelationType


def _build_ten_node_fixture(shard_dir: Path) -> ShardBundle:
    """Create a synthetic 10-node Linux eBPF `.kshard` fixture matching Section 3 & 7 of SPEC.md."""
    nodes = [
        ShardNode(
            id="ebpf",
            type=NodeType.RUNTIME,
            label="eBPF",
            aliases=["Extended Berkeley Packet Filter"],
            summary="In-kernel virtual machine allowing sandboxed event-driven programs.",
        ),
        ShardNode(
            id="ebpf_verifier",
            type=NodeType.MECHANISM,
            label="eBPF Verifier",
            aliases=["BPF Verifier"],
            summary="Static analyzer enforcing memory safety and bounded execution before JIT.",
        ),
        ShardNode(
            id="unbounded_loop",
            type=NodeType.ERROR_MODE,
            label="Unbounded Loop",
            aliases=[],
            summary="Non-terminating kernel loop hazard prevented by DAG and loop bounds checks.",
        ),
        ShardNode(
            id="ebpf_jit",
            type=NodeType.MECHANISM,
            label="eBPF JIT Compiler",
            aliases=["BPF JIT"],
            summary="Translates verified eBPF bytecode into native machine instructions.",
        ),
        ShardNode(
            id="xdp",
            type=NodeType.MECHANISM,
            label="XDP",
            aliases=["eXpress Data Path"],
            summary="High-performance programmable packet hook running inside the NIC driver.",
        ),
        ShardNode(
            id="nic_driver",
            type=NodeType.RUNTIME,
            label="NIC Driver RX Path",
            aliases=["NIC Driver"],
            summary="Device driver receive ring context prior to generic kernel networking.",
        ),
        ShardNode(
            id="sk_buff",
            type=NodeType.DATA_STRUCTURE,
            label="sk_buff",
            aliases=["Socket Buffer"],
            summary="Core Linux kernel network packet metadata and buffer structure.",
        ),
        ShardNode(
            id="ebpf_maps",
            type=NodeType.DATA_STRUCTURE,
            label="eBPF Maps",
            aliases=["BPF Maps"],
            summary="Concurrent key-value and ring-buffer structures shared across kernel and user space.",
        ),
        ShardNode(
            id="ring_buffer",
            type=NodeType.DATA_STRUCTURE,
            label="BPF Ring Buffer",
            aliases=["BPF_MAP_TYPE_RINGBUF"],
            summary="Multi-producer single-consumer lock-efficient event buffer for user-space telemetry.",
        ),
        ShardNode(
            id="btf",
            type=NodeType.PROTOCOL,
            label="BPF Type Format",
            aliases=["BTF"],
            summary="Compact debug type metadata enabling CO-RE struct field relocations across kernels.",
        ),
    ]

    sources_list = ["qwen2.5-coder:14b", "deepseek-coder-v2:16b"]
    edges = [
        ShardEdge(
            id="edge_0001",
            src="ebpf_verifier",
            rel=RelationType.PART_OF,
            dst="ebpf",
            confidence=0.98,
            consensus_count=2,
            sources=sources_list,
            evidence="The eBPF verifier is a core load-time subsystem of the Linux eBPF runtime.",
        ),
        ShardEdge(
            id="edge_0002",
            src="ebpf_verifier",
            rel=RelationType.PREVENTS,
            dst="unbounded_loop",
            confidence=0.96,
            consensus_count=2,
            sources=sources_list,
            evidence="The eBPF verifier rejects unbounded loops to guarantee program termination.",
        ),
        ShardEdge(
            id="edge_0003",
            src="ebpf_jit",
            rel=RelationType.DEPENDS_ON,
            dst="ebpf_verifier",
            confidence=0.94,
            consensus_count=2,
            sources=sources_list,
            evidence="eBPF bytecode passes verification before JIT compilation to native machine code.",
        ),
        ShardEdge(
            id="edge_0004",
            src="xdp",
            rel=RelationType.USES,
            dst="ebpf",
            confidence=0.95,
            consensus_count=2,
            sources=sources_list,
            evidence="XDP executes verified eBPF programs on incoming network frames.",
        ),
        ShardEdge(
            id="edge_0005",
            src="xdp",
            rel=RelationType.EXECUTES_IN,
            dst="nic_driver",
            confidence=0.97,
            consensus_count=2,
            sources=sources_list,
            evidence="Native XDP runs directly inside the NIC driver's RX poll routine.",
        ),
        ShardEdge(
            id="edge_0006",
            src="nic_driver",
            rel=RelationType.BYPASSES,
            dst="sk_buff",
            confidence=0.91,
            consensus_count=2,
            sources=sources_list,
            evidence="Dropping or redirecting frames at the NIC driver XDP hook avoids sk_buff allocation.",
        ),
        ShardEdge(
            id="edge_0007",
            src="ebpf",
            rel=RelationType.ALLOCATES,
            dst="ebpf_maps",
            confidence=0.93,
            consensus_count=2,
            sources=sources_list,
            evidence="eBPF programs persist state and share telemetry via kernel-managed eBPF maps.",
        ),
        ShardEdge(
            id="edge_0008",
            src="ring_buffer",
            rel=RelationType.EXTENDS,
            dst="ebpf_maps",
            confidence=0.90,
            consensus_count=2,
            sources=sources_list,
            evidence="BPF_MAP_TYPE_RINGBUF specializes eBPF maps for ordered ring-buffer streaming.",
        ),
        ShardEdge(
            id="edge_0009",
            src="btf",
            rel=RelationType.GUARANTEES,
            dst="ebpf",
            confidence=0.89,
            consensus_count=2,
            sources=sources_list,
            evidence="BTF type metadata enables portable CO-RE field offset relocation for eBPF programs.",
        ),
    ]

    probes = [
        EvalProbe(
            id="eval_0001",
            probe_type=ProbeType.SINGLE_HOP,
            hops=1,
            path=["ebpf_verifier", "PREVENTS", "unbounded_loop"],
            question="Which hazard does the eBPF verifier prevent to ensure kernel termination?",
            reference_answer="The eBPF verifier prevents unbounded loops via static control-flow and bounded-loop verification.",
            required_concepts=["unbounded loop", "eBPF verifier"],
        ),
        EvalProbe(
            id="eval_0002",
            probe_type=ProbeType.MULTI_HOP,
            hops=2,
            path=["xdp", "EXECUTES_IN", "nic_driver", "BYPASSES", "sk_buff"],
            question="Why does native XDP achieve lower packet-drop latency than higher network stack hooks?",
            reference_answer="XDP runs directly in the NIC driver RX path before the kernel allocates an sk_buff structure.",
            required_concepts=["NIC driver", "sk_buff"],
        ),
        EvalProbe(
            id="eval_0003",
            probe_type=ProbeType.REVERSE_DIRECTION,
            hops=1,
            path=["ebpf_jit", "DEPENDS_ON", "ebpf_verifier"],
            question="Which load-time component must approve eBPF bytecode before the eBPF JIT compiler translates it?",
            reference_answer="The eBPF verifier must validate memory safety and termination before the eBPF JIT compiler runs.",
            required_concepts=["eBPF verifier"],
        ),
    ]

    return write_shard_directory(
        shard_dir,
        shard_id="systems.linux-ebpf",
        title="Linux Networking & eBPF",
        domain="coding-systems",
        sources=[
            SourceEntry(model_id="qwen2.5-coder:14b", quantization="Q4_K_M", role="extractor"),
            SourceEntry(model_id="deepseek-coder-v2:16b", quantization="Q4_K_M", role="extractor"),
        ],
        nodes=nodes,
        edges=edges,
        eval_probes=probes,
        created_at="2026-12-28T18:30:00Z",
    )


def test_ten_node_fixture_pack_unpack_inspect_and_cli(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    bundle = _build_ten_node_fixture(shard_dir)
    assert len(bundle.nodes) == 10
    assert len(bundle.edges) == 9
    assert len(bundle.eval_probes) == 3

    loaded = load_shard(shard_dir, require_no_orphans=True)
    assert loaded.manifest.shard_id == "systems.linux-ebpf"

    archive_path = tmp_path / "systems.linux-ebpf.kshard.tar.zst"
    packed = pack_shard(shard_dir, archive_path)
    assert packed.is_file()

    # Validate directly on compressed archive
    archived_bundle = validate_shard(archive_path, require_no_orphans=True)
    assert archived_bundle.manifest.checksums == bundle.manifest.checksums

    unpacked_dir = tmp_path / "unpacked.kshard"
    unpacked_bundle = unpack_shard(archive_path, unpacked_dir)
    assert unpacked_bundle.manifest.stats.nodes == 10

    summary = inspect_shard(archive_path)
    assert summary["graph_health"]["orphan_node_count"] == 0
    assert summary["stats"]["nodes"] == 10

    # Verify CLI round-trip
    runner = CliRunner()
    res_val = runner.invoke(app, ["validate", "--no-orphans", str(shard_dir)])
    assert res_val.exit_code == 0
    assert "VALID" in res_val.stdout

    cli_archive = tmp_path / "cli.kshard.tar.zst"
    res_pack = runner.invoke(app, ["pack", str(shard_dir), "--out", str(cli_archive)])
    assert res_pack.exit_code == 0

    cli_unpacked = tmp_path / "cli_unpacked.kshard"
    res_unpack = runner.invoke(app, ["unpack", str(cli_archive), "--out", str(cli_unpacked)])
    assert res_unpack.exit_code == 0

    res_insp = runner.invoke(app, ["inspect", str(cli_archive)])
    assert res_insp.exit_code == 0
    assert "systems.linux-ebpf" in res_insp.stdout

    res_insp_json = runner.invoke(app, ["inspect", "--json", str(cli_archive)])
    assert res_insp_json.exit_code == 0
    parsed = json.loads(res_insp_json.stdout)
    assert parsed["shard_id"] == "systems.linux-ebpf"


def test_corrupting_single_byte_in_edges_jsonl_fails_checksum_validation(tmp_path: Path) -> None:
    shard_dir = tmp_path / "corrupt.kshard"
    _build_ten_node_fixture(shard_dir)

    edges_file = shard_dir / "edges.jsonl"
    raw = bytearray(edges_file.read_bytes())
    # Corrupt 1 byte inside evidence text without breaking JSON syntax
    idx = raw.index(b"termination")
    raw[idx] = ord("T")
    edges_file.write_bytes(bytes(raw))

    with pytest.raises(ShardValidationError, match=r"SHA-256 checksum mismatch for edges\.jsonl"):
        validate_shard(shard_dir)

    runner = CliRunner()
    res = runner.invoke(app, ["validate", str(shard_dir)])
    assert res.exit_code == 1


def test_referential_integrity_orphan_and_malicious_archive_rejections(tmp_path: Path) -> None:
    shard_dir = tmp_path / "dangling.kshard"
    _build_ten_node_fixture(shard_dir)

    # 1. Dangling edge dst with recomputed checksum so it reaches referential check
    from kshard.container import compute_sha256_prefixed

    edges_path = shard_dir / "edges.jsonl"
    mutated_edges = edges_path.read_text("utf-8").replace('"unbounded_loop"', '"ghost_node"', 1)
    edges_path.write_text(mutated_edges, encoding="utf-8")

    manifest_path = shard_dir / "manifest.json"
    manifest_obj = json.loads(manifest_path.read_text("utf-8"))
    manifest_obj["checksums"]["edges.jsonl"] = compute_sha256_prefixed(edges_path.read_bytes())
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    with pytest.raises(ShardValidationError, match="missing dst node 'ghost_node'"):
        validate_shard(shard_dir)

    # 2. Orphan node detection
    orphan_dir = tmp_path / "orphan.kshard"
    _build_ten_node_fixture(orphan_dir)
    nodes_path = orphan_dir / "nodes.jsonl"
    extra_node = json.dumps(
        {
            "id": "isolated_concept",
            "type": "Concept",
            "label": "Isolated Concept",
            "aliases": [],
            "summary": "Unconnected orphan node.",
        }
    )
    nodes_path.write_text(nodes_path.read_text("utf-8") + extra_node + "\n", encoding="utf-8")
    m2_path = orphan_dir / "manifest.json"
    m2 = json.loads(m2_path.read_text("utf-8"))
    m2["stats"]["nodes"] = 11
    m2["checksums"]["nodes.jsonl"] = compute_sha256_prefixed(nodes_path.read_bytes())
    m2_path.write_text(json.dumps(m2, indent=2), encoding="utf-8")

    with pytest.raises(ShardValidationError, match="Orphan degree-0 nodes detected"):
        validate_shard(orphan_dir, require_no_orphans=True)

    # 3. Malicious zip-slip .tar.zst archive rejected during unpack
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        evil = tarfile.TarInfo(name="../../escaped.txt")
        payload = b"pwned"
        evil.size = len(payload)
        tf.addfile(evil, io.BytesIO(payload))
    evil_archive = tmp_path / "evil.kshard.tar.zst"
    evil_archive.write_bytes(zstd.ZstdCompressor().compress(tar_buf.getvalue()))

    with pytest.raises(ValueError, match="parent traversal"):
        unpack_shard(evil_archive, tmp_path / "dest")


def test_negative_container_and_cli_error_branches(tmp_path: Path) -> None:
    from kshard.container import compute_sha256_prefixed

    runner = CliRunner()

    # Missing directory / archive error paths
    assert runner.invoke(app, ["validate", str(tmp_path / "nonexistent")]).exit_code == 1
    assert (
        runner.invoke(
            app, ["pack", str(tmp_path / "missing.kshard"), "--out", str(tmp_path / "a.tar.zst")]
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app, ["unpack", str(tmp_path / "missing.tar.zst"), "--out", str(tmp_path / "out")]
        ).exit_code
        == 1
    )
    assert runner.invoke(app, ["inspect", str(tmp_path / "nonexistent")]).exit_code == 1

    # Missing required files
    incomplete = tmp_path / "incomplete.kshard"
    incomplete.mkdir()
    (incomplete / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ShardValidationError, match="Missing required"):
        validate_shard(incomplete)

    # Malformed manifest JSON & JSON Schema failure
    bad_json = tmp_path / "bad_json.kshard"
    _build_ten_node_fixture(bad_json)
    (bad_json / "manifest.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ShardValidationError, match="malformed JSON"):
        validate_shard(bad_json)

    bad_schema = tmp_path / "bad_schema.kshard"
    _build_ten_node_fixture(bad_schema)
    m = json.loads((bad_schema / "manifest.json").read_text("utf-8"))
    m["extra_illegal_key"] = 123
    (bad_schema / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ShardValidationError, match=r"manifest\.schema\.json"):
        validate_shard(bad_schema)

    # Malformed JSONL line & duplicate node ID & stats mismatch
    bad_jsonl = tmp_path / "bad_jsonl.kshard"
    _build_ten_node_fixture(bad_jsonl)
    (bad_jsonl / "nodes.jsonl").write_text("{broken\n", encoding="utf-8")
    m = json.loads((bad_jsonl / "manifest.json").read_text("utf-8"))
    m["checksums"]["nodes.jsonl"] = compute_sha256_prefixed(
        (bad_jsonl / "nodes.jsonl").read_bytes()
    )
    (bad_jsonl / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ShardValidationError, match="malformed JSON"):
        validate_shard(bad_jsonl)

    dup_dir = tmp_path / "dup.kshard"
    _build_ten_node_fixture(dup_dir)
    first_line = (dup_dir / "nodes.jsonl").read_text("utf-8").splitlines()[0]
    (dup_dir / "nodes.jsonl").write_text(
        (dup_dir / "nodes.jsonl").read_text("utf-8") + first_line + "\n", encoding="utf-8"
    )
    m = json.loads((dup_dir / "manifest.json").read_text("utf-8"))
    m["checksums"]["nodes.jsonl"] = compute_sha256_prefixed((dup_dir / "nodes.jsonl").read_bytes())
    (dup_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ShardValidationError, match="Duplicate node id"):
        validate_shard(dup_dir)

    stats_dir = tmp_path / "stats.kshard"
    _build_ten_node_fixture(stats_dir)
    m = json.loads((stats_dir / "manifest.json").read_text("utf-8"))
    m["stats"]["nodes"] = 999
    (stats_dir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ShardValidationError, match=r"manifest\.stats\.nodes"):
        validate_shard(stats_dir)

    # Corrupt zstd stream & non-archive unpack check
    corrupt_zst = tmp_path / "corrupt.tar.zst"
    corrupt_zst.write_bytes(b"not-valid-zstd")
    with pytest.raises(ShardValidationError, match="Corrupt Zstandard"):
        validate_shard(corrupt_zst)

    with pytest.raises(ShardValidationError, match=r"Expected a \.tar\.zst"):
        unpack_shard(stats_dir, tmp_path / "out")

    with pytest.raises(ShardValidationError, match=r"uncompressed \.kshard directory"):
        pack_shard(corrupt_zst, tmp_path / "out2.tar.zst")

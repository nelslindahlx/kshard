"""`.kshard` v0.1 directory & `.tar.zst` container writer, validator, packer, and inspector."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema
import zstandard as zstd
from pydantic import ValidationError

from kshard import SPEC_VERSION
from kshard._security import ensure_within_base, validate_tar_member
from kshard.models import (
    EvalProbe,
    ProbeType,
    ShardBundle,
    ShardChecksums,
    ShardEdge,
    ShardManifest,
    ShardNode,
    ShardStats,
    SourceEntry,
)
from kshard.ontology import CORE_SYSTEMS_ONTOLOGY_ID, NodeType, RelationType

REQUIRED_SHARD_FILES: tuple[str, str, str, str] = (
    "manifest.json",
    "nodes.jsonl",
    "edges.jsonl",
    "eval.jsonl",
)
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 256 * 1024 * 1024  # 256 MiB decompression safety cap


class ShardValidationError(ValueError):
    """Raised when a `.kshard` directory or archive violates v0.1 spec invariants."""


def compute_sha256_prefixed(payload: bytes) -> str:
    """Compute a `sha256:<hex>` digest over raw file bytes."""
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _locate_schemas_dir() -> Path:
    """Locate bundled JSON Schemas across editable checkouts and installed wheels."""
    pkg_schemas = Path(__file__).resolve().parent / "schemas"
    if pkg_schemas.is_dir() and (pkg_schemas / "manifest.schema.json").is_file():
        return pkg_schemas
    repo_schemas = Path(__file__).resolve().parents[2] / "schemas"
    if repo_schemas.is_dir() and (repo_schemas / "manifest.schema.json").is_file():
        return repo_schemas
    raise FileNotFoundError("Could not locate kshard JSON Schemas directory.")


@lru_cache(maxsize=4)
def _get_json_validator(schema_filename: str) -> jsonschema.Draft202012Validator:
    schema_path = _locate_schemas_dir() / schema_filename
    schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema_obj)
    return jsonschema.Draft202012Validator(schema_obj)


def _validate_against_json_schema(instance: Any, schema_filename: str, context: str) -> None:
    validator = _get_json_validator(schema_filename)
    errors = sorted(validator.iter_errors(instance), key=lambda err: list(err.absolute_path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.absolute_path) or "<root>"
        raise ShardValidationError(f"{context} failed {schema_filename} at {loc}: {first.message}")


def _is_archive_path(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".tar.zst") or name.endswith(".zst")


def _serialize_jsonl(records: list[dict[str, Any]]) -> bytes:
    if not records:
        return b""
    lines = [json.dumps(item, ensure_ascii=False, separators=(",", ":")) for item in records]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _parse_jsonl(raw_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    text = raw_bytes.decode("utf-8")
    out: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ShardValidationError(
                f"{filename}:{line_no} contains malformed JSON: {exc.msg}"
            ) from exc
        if not isinstance(obj, dict):
            raise ShardValidationError(f"{filename}:{line_no} must be a JSON object")
        out.append(obj)
    return out


def _decompress_zst_bounded(archive_path: Path) -> bytes:
    if not archive_path.is_file():
        raise ShardValidationError(f"Archive path does not exist: {archive_path}")
    dctx = zstd.ZstdDecompressor()
    chunks: list[bytes] = []
    total = 0
    try:
        with archive_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                    raise ShardValidationError(
                        f"Archive {archive_path.name} exceeds {MAX_ARCHIVE_UNCOMPRESSED_BYTES} byte safety cap"
                    )
                chunks.append(chunk)
    except zstd.ZstdError as exc:
        raise ShardValidationError(
            f"Corrupt Zstandard stream in {archive_path.name}: {exc}"
        ) from exc
    return b"".join(chunks)


def _extract_tar_bytes_safely(tar_bytes: bytes, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
            members = tf.getmembers()
            if not members:
                raise ShardValidationError("Archive contains zero tar entries")
            for member in members:
                target_path = validate_tar_member(member, dest_dir)
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                else:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        raise ShardValidationError(f"Could not read archive entry {member.name!r}")
                    target_path.write_bytes(extracted.read())
    except tarfile.TarError as exc:
        raise ShardValidationError(f"Corrupt tar archive: {exc}") from exc


def _resolve_shard_root_in_dir(extracted_dir: Path) -> Path:
    """Support archives with files at root or wrapped in a single `<id>.kshard/` folder."""
    if all((extracted_dir / req).is_file() for req in REQUIRED_SHARD_FILES):
        return extracted_dir
    subdirs = [p for p in extracted_dir.iterdir() if p.is_dir()]
    files = [p for p in extracted_dir.iterdir() if p.is_file()]
    if len(subdirs) == 1 and not files:
        return subdirs[0]
    return extracted_dir


def _validate_directory(shard_dir: Path, *, require_no_orphans: bool = False) -> ShardBundle:
    if not shard_dir.is_dir():
        raise ShardValidationError(f"Shard directory does not exist: {shard_dir}")

    missing = [name for name in REQUIRED_SHARD_FILES if not (shard_dir / name).is_file()]
    if missing:
        raise ShardValidationError(f"Missing required .kshard root files: {missing}")

    try:
        manifest_raw = json.loads((shard_dir / "manifest.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ShardValidationError(f"manifest.json contains malformed JSON: {exc.msg}") from exc

    _validate_against_json_schema(manifest_raw, "manifest.schema.json", "manifest.json")
    try:
        manifest = ShardManifest.model_validate(manifest_raw)
    except ValidationError as exc:
        raise ShardValidationError(f"manifest.json failed model validation: {exc}") from exc

    nodes_bytes = (shard_dir / "nodes.jsonl").read_bytes()
    edges_bytes = (shard_dir / "edges.jsonl").read_bytes()
    eval_bytes = (shard_dir / "eval.jsonl").read_bytes()

    expected_checksums = {
        "nodes.jsonl": manifest.checksums.nodes_jsonl,
        "edges.jsonl": manifest.checksums.edges_jsonl,
        "eval.jsonl": manifest.checksums.eval_jsonl,
    }
    actual_checksums = {
        "nodes.jsonl": compute_sha256_prefixed(nodes_bytes),
        "edges.jsonl": compute_sha256_prefixed(edges_bytes),
        "eval.jsonl": compute_sha256_prefixed(eval_bytes),
    }
    for fname, expected in expected_checksums.items():
        actual = actual_checksums[fname]
        if actual != expected:
            raise ShardValidationError(
                f"SHA-256 checksum mismatch for {fname}: manifest expected {expected}, computed {actual}"
            )

    raw_nodes = _parse_jsonl(nodes_bytes, "nodes.jsonl")
    nodes: list[ShardNode] = []
    seen_node_ids: set[str] = set()
    for idx, item in enumerate(raw_nodes, start=1):
        _validate_against_json_schema(item, "node.schema.json", f"nodes.jsonl:{idx}")
        try:
            node = ShardNode.model_validate(item)
        except ValidationError as exc:
            raise ShardValidationError(f"nodes.jsonl:{idx} failed validation: {exc}") from exc
        if node.id in seen_node_ids:
            raise ShardValidationError(f"Duplicate node id {node.id!r} in nodes.jsonl:{idx}")
        seen_node_ids.add(node.id)
        nodes.append(node)

    raw_edges = _parse_jsonl(edges_bytes, "edges.jsonl")
    edges: list[ShardEdge] = []
    seen_edge_ids: set[str] = set()
    connected_nodes: set[str] = set()
    for idx, item in enumerate(raw_edges, start=1):
        _validate_against_json_schema(item, "edge.schema.json", f"edges.jsonl:{idx}")
        try:
            edge = ShardEdge.model_validate(item)
        except ValidationError as exc:
            raise ShardValidationError(f"edges.jsonl:{idx} failed validation: {exc}") from exc
        if edge.id in seen_edge_ids:
            raise ShardValidationError(f"Duplicate edge id {edge.id!r} in edges.jsonl:{idx}")
        if edge.src not in seen_node_ids:
            raise ShardValidationError(
                f"edges.jsonl:{idx} references missing src node {edge.src!r}"
            )
        if edge.dst not in seen_node_ids:
            raise ShardValidationError(
                f"edges.jsonl:{idx} references missing dst node {edge.dst!r}"
            )
        seen_edge_ids.add(edge.id)
        connected_nodes.add(edge.src)
        connected_nodes.add(edge.dst)
        edges.append(edge)

    raw_evals = _parse_jsonl(eval_bytes, "eval.jsonl")
    eval_probes: list[EvalProbe] = []
    seen_eval_ids: set[str] = set()
    for idx, item in enumerate(raw_evals, start=1):
        _validate_against_json_schema(item, "eval.schema.json", f"eval.jsonl:{idx}")
        try:
            probe = EvalProbe.model_validate(item)
        except ValidationError as exc:
            raise ShardValidationError(f"eval.jsonl:{idx} failed validation: {exc}") from exc
        if probe.id in seen_eval_ids:
            raise ShardValidationError(f"Duplicate eval probe id {probe.id!r} in eval.jsonl:{idx}")
        for path_node_id in probe.path[0::2]:
            if path_node_id not in seen_node_ids:
                raise ShardValidationError(
                    f"eval.jsonl:{idx} path references missing node {path_node_id!r}"
                )
        seen_eval_ids.add(probe.id)
        eval_probes.append(probe)

    if manifest.stats.nodes != len(nodes):
        raise ShardValidationError(
            f"manifest.stats.nodes ({manifest.stats.nodes}) != actual nodes ({len(nodes)})"
        )
    if manifest.stats.edges != len(edges):
        raise ShardValidationError(
            f"manifest.stats.edges ({manifest.stats.edges}) != actual edges ({len(edges)})"
        )
    if manifest.stats.eval_probes != len(eval_probes):
        raise ShardValidationError(
            f"manifest.stats.eval_probes ({manifest.stats.eval_probes}) != actual eval probes ({len(eval_probes)})"
        )

    if require_no_orphans and nodes:
        orphans = sorted(seen_node_ids - connected_nodes)
        if orphans:
            raise ShardValidationError(f"Orphan degree-0 nodes detected: {orphans}")

    return ShardBundle(manifest=manifest, nodes=nodes, edges=edges, eval_probes=eval_probes)


def validate_shard(shard_path: Path, *, require_no_orphans: bool = False) -> ShardBundle:
    """Validate an uncompressed `.kshard` directory or `.kshard.tar.zst` archive."""
    if _is_archive_path(shard_path):
        tar_bytes = _decompress_zst_bounded(shard_path)
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            _extract_tar_bytes_safely(tar_bytes, tmp_dir)
            root_dir = _resolve_shard_root_in_dir(tmp_dir)
            return _validate_directory(root_dir, require_no_orphans=require_no_orphans)
    return _validate_directory(shard_path, require_no_orphans=require_no_orphans)


def load_shard(shard_path: Path, *, require_no_orphans: bool = False) -> ShardBundle:
    """Load and validate a `.kshard` directory or `.kshard.tar.zst` archive into memory."""
    return validate_shard(shard_path, require_no_orphans=require_no_orphans)


def write_shard_directory(
    out_dir: Path,
    *,
    shard_id: str,
    title: str,
    domain: str,
    sources: list[SourceEntry],
    nodes: list[ShardNode],
    edges: list[ShardEdge],
    eval_probes: list[EvalProbe],
    version: str = "1.0.0",
    ontology: str = CORE_SYSTEMS_ONTOLOGY_ID,
    license_id: str = "Apache-2.0",
    created_at: str | None = None,
    base_dir: Path | None = None,
    require_no_orphans: bool = True,
) -> ShardBundle:
    """Write a complete `.kshard` directory with computed SHA-256 checksums and validate it."""
    target_dir = (
        ensure_within_base(out_dir, base_dir) if base_dir is not None else out_dir.resolve()
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    nodes_bytes = _serialize_jsonl([n.model_dump(mode="json") for n in nodes])
    edges_bytes = _serialize_jsonl([e.model_dump(mode="json") for e in edges])
    eval_bytes = _serialize_jsonl([p.model_dump(mode="json") for p in eval_probes])

    checksums = ShardChecksums.model_validate(
        {
            "nodes.jsonl": compute_sha256_prefixed(nodes_bytes),
            "edges.jsonl": compute_sha256_prefixed(edges_bytes),
            "eval.jsonl": compute_sha256_prefixed(eval_bytes),
        }
    )
    timestamp = (
        created_at
        if created_at is not None
        else datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    manifest = ShardManifest(
        spec_version=SPEC_VERSION,
        shard_id=shard_id,
        version=version,
        title=title,
        domain=domain,
        ontology=ontology,
        created_at=timestamp,
        license=license_id,
        sources=sources,
        stats=ShardStats(nodes=len(nodes), edges=len(edges), eval_probes=len(eval_probes)),
        checksums=checksums,
    )
    manifest_bytes = (
        json.dumps(manifest.model_dump(mode="json", by_alias=True), indent=2, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")

    (target_dir / "nodes.jsonl").write_bytes(nodes_bytes)
    (target_dir / "edges.jsonl").write_bytes(edges_bytes)
    (target_dir / "eval.jsonl").write_bytes(eval_bytes)
    (target_dir / "manifest.json").write_bytes(manifest_bytes)

    return validate_shard(target_dir, require_no_orphans=require_no_orphans)


def pack_shard(
    shard_dir: Path,
    out_archive: Path,
    *,
    compression_level: int = 3,
    base_dir: Path | None = None,
) -> Path:
    """Validate an uncompressed `.kshard` directory and pack it into a `.kshard.tar.zst` archive."""
    if _is_archive_path(shard_dir):
        raise ShardValidationError("pack_shard expects an uncompressed .kshard directory")

    validate_shard(shard_dir)
    target_archive = (
        ensure_within_base(out_archive, base_dir) if base_dir is not None else out_archive.resolve()
    )
    target_archive.parent.mkdir(parents=True, exist_ok=True)

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for fname in REQUIRED_SHARD_FILES:
            raw = (shard_dir / fname).read_bytes()
            info = tarfile.TarInfo(name=fname)
            info.size = len(raw)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))

    cctx = zstd.ZstdCompressor(level=compression_level)
    compressed = cctx.compress(tar_buf.getvalue())
    target_archive.write_bytes(compressed)

    # Verify archive round-trip immediately
    validate_shard(target_archive)
    return target_archive


def unpack_shard(
    archive_path: Path,
    out_dir: Path,
    *,
    base_dir: Path | None = None,
) -> ShardBundle:
    """Safely unpack a `.kshard.tar.zst` archive into `out_dir` and validate its contents."""
    if not _is_archive_path(archive_path):
        raise ShardValidationError(f"Expected a .tar.zst archive path, got: {archive_path}")

    target_dir = (
        ensure_within_base(out_dir, base_dir) if base_dir is not None else out_dir.resolve()
    )
    tar_bytes = _decompress_zst_bounded(archive_path)

    with tempfile.TemporaryDirectory() as tmp_str:
        staging_dir = Path(tmp_str)
        _extract_tar_bytes_safely(tar_bytes, staging_dir)
        staged_root = _resolve_shard_root_in_dir(staging_dir)
        _validate_directory(staged_root)

        target_dir.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED_SHARD_FILES:
            (target_dir / fname).write_bytes((staged_root / fname).read_bytes())

    return validate_shard(target_dir)


def inspect_shard(shard_path: Path) -> dict[str, Any]:
    """Inspect a `.kshard` directory or archive and compute structural & quality statistics."""
    bundle = validate_shard(shard_path)
    node_type_counts = Counter(n.type.value for n in bundle.nodes)
    rel_type_counts = Counter(e.rel.value for e in bundle.edges)
    probe_type_counts = Counter(p.probe_type.value for p in bundle.eval_probes)

    degree_by_node: dict[str, int] = {n.id: 0 for n in bundle.nodes}
    for edge in bundle.edges:
        degree_by_node[edge.src] += 1
        degree_by_node[edge.dst] += 1

    orphan_nodes = sorted(nid for nid, deg in degree_by_node.items() if deg == 0)
    mean_degree = sum(degree_by_node.values()) / len(degree_by_node) if degree_by_node else 0.0
    max_degree = max(degree_by_node.values()) if degree_by_node else 0
    mean_confidence = (
        sum(e.confidence for e in bundle.edges) / len(bundle.edges) if bundle.edges else 0.0
    )
    min_consensus = min((e.consensus_count for e in bundle.edges), default=0)

    return {
        "shard_id": bundle.manifest.shard_id,
        "spec_version": bundle.manifest.spec_version,
        "version": bundle.manifest.version,
        "title": bundle.manifest.title,
        "domain": bundle.manifest.domain,
        "ontology": bundle.manifest.ontology,
        "license": bundle.manifest.license,
        "created_at": bundle.manifest.created_at,
        "sources": [s.model_dump(mode="json") for s in bundle.manifest.sources],
        "stats": bundle.manifest.stats.model_dump(mode="json"),
        "checksums_verified": True,
        "node_types": {
            nt.value: node_type_counts[nt.value]
            for nt in NodeType
            if node_type_counts[nt.value] > 0
        },
        "relation_types": {
            rt.value: rel_type_counts[rt.value]
            for rt in RelationType
            if rel_type_counts[rt.value] > 0
        },
        "probe_types": {
            pt.value: probe_type_counts[pt.value]
            for pt in ProbeType
            if probe_type_counts[pt.value] > 0
        },
        "graph_health": {
            "orphan_node_count": len(orphan_nodes),
            "orphan_nodes": orphan_nodes,
            "mean_degree": round(mean_degree, 3),
            "max_degree": max_degree,
            "mean_confidence": round(mean_confidence, 4),
            "min_consensus_count": min_consensus,
        },
    }

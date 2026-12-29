"""Bidirectional mappers and JSON / sharded JSONL IO between `.kshard` and KnowledgeReduce v1.6.1 / BeliefAudit."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from kshard._security import ensure_within_base, validate_shard_id
from kshard.config import EvalGenerationConfig
from kshard.container import write_shard_directory
from kshard.extract.eval_gen import generate_eval_probes
from kshard.interop.kr_schema import (
    KR_SHARD_SCHEMA_VERSION,
    KRClaim,
    KRConflictRecord,
    KREntity,
    KREvidence,
    KRKnowledgeLayer,
    KRLayerData,
    KRLayerTier,
    KRRelation,
    KRReliabilityRating,
    KRShardFormatError,
    KRSourceDocument,
    KRSourceType,
    sanitize_kr_layer_id,
    validate_kr_layer_integrity,
)
from kshard.models import ShardBundle, ShardEdge, ShardNode, SourceEntry
from kshard.ontology import (
    CORE_SYSTEMS_ONTOLOGY_ID,
    NodeType,
    RelationType,
    to_snake_case_id,
)

TModel = TypeVar("TModel", bound=BaseModel)

_ENTITY_TYPE_MAP: dict[str, NodeType] = {
    "CONCEPT": NodeType.CONCEPT,
    "TOPIC": NodeType.CONCEPT,
    "TOOL": NodeType.TOOL,
    "BENCHMARK": NodeType.TOOL,
    "PROTOCOL": NodeType.PROTOCOL,
    "MECHANISM": NodeType.MECHANISM,
    "DATASTRUCTURE": NodeType.DATA_STRUCTURE,
    "DATA_STRUCTURE": NodeType.DATA_STRUCTURE,
    "RUNTIME": NodeType.RUNTIME,
    "MODEL": NodeType.RUNTIME,
    "ERRORMODE": NodeType.ERROR_MODE,
    "ERROR_MODE": NodeType.ERROR_MODE,
    "API": NodeType.API,
}

_PREDICATE_FALLBACK_MAP: dict[str, RelationType] = {
    "DEFINES_BASELINE": RelationType.CONSTRAINS,
    "CANONICAL_STANCE": RelationType.GUARANTEES,
    "ASSERTS_STANCE": RelationType.OUTPUTS,
    "REQUIRES": RelationType.DEPENDS_ON,
    "CONTAINS": RelationType.PART_OF,
    "HAS_PART": RelationType.PART_OF,
    "MITIGATES": RelationType.PREVENTS,
    "BLOCKS": RelationType.PREVENTS,
    "TRIGGERS": RelationType.CAUSES,
    "PRODUCES": RelationType.OUTPUTS,
    "CALLS": RelationType.USES,
    "INVOKES": RelationType.USES,
    "RUNS_ON": RelationType.EXECUTES_IN,
    "RUNS_IN": RelationType.EXECUTES_IN,
    "COMPILES_TO": RelationType.TRANSFORMS,
    "ALTERNATIVE_TO": RelationType.CONTRASTS_WITH,
    "SUPERSEDES": RelationType.REPLACES,
}


def _map_kr_entity_type(raw_type: str, attributes: dict[str, Any]) -> NodeType:
    preserved = attributes.get("kshard_node_type")
    if isinstance(preserved, str):
        for nt in NodeType:
            if nt.value == preserved:
                return nt
    for nt in NodeType:
        if nt.value.lower() == raw_type.strip().lower():
            return nt
    cleaned = re.sub(r"[^A-Z_]", "", raw_type.strip().upper())
    return _ENTITY_TYPE_MAP.get(cleaned, NodeType.CONCEPT)


def _map_kr_predicate(raw_pred: str) -> RelationType:
    upper = re.sub(r"[^A-Z0-9]+", "_", raw_pred.strip().upper()).strip("_")
    for rt in RelationType:
        if rt.value == upper:
            return rt
    if upper in _PREDICATE_FALLBACK_MAP:
        return _PREDICATE_FALLBACK_MAP[upper]
    return RelationType.USES


def kshard_to_kr_layer(
    bundle: ShardBundle,
    *,
    tier: KRLayerTier = KRLayerTier.CURATED,
) -> KRLayerData:
    """Convert a validated `.kshard` bundle into a lossless KnowledgeReduce v1.6.1 `KRLayerData`."""
    manifest = bundle.manifest
    layer_id = sanitize_kr_layer_id(f"kshard-{manifest.shard_id}")
    created_dt = datetime.fromisoformat(
        manifest.created_at[:-1] + "+00:00"
        if manifest.created_at.endswith("Z")
        else manifest.created_at
    )

    sources_by_model: dict[str, KRSourceDocument] = {}
    for src in manifest.sources:
        sid = f"src-{sanitize_kr_layer_id(src.model_id)}"
        uri = f"kshard://{manifest.shard_id}/source/{src.model_id}"
        sources_by_model[src.model_id] = KRSourceDocument(
            source_id=sid,
            uri=uri,
            source_type=KRSourceType.AGENT,
            title=f"{manifest.title} :: {src.model_id} ({src.quantization})",
            author=src.model_id,
            fetched_at=created_dt,
            content=f"kshard {manifest.shard_id} v{manifest.version} extractor {src.model_id}",
            trust_weight=0.9,
            metadata={
                "model_id": src.model_id,
                "quantization": src.quantization,
                "role": src.role,
                "shard_id": manifest.shard_id,
            },
        )
    default_source = next(iter(sources_by_model.values()))

    entities: list[KREntity] = []
    for node in bundle.nodes:
        entities.append(
            KREntity(
                entity_id=node.id,
                canonical_name=node.label,
                entity_type=node.type.value,
                aliases=list(node.aliases),
                attributes={
                    "summary": node.summary,
                    "kshard_node_type": node.type.value,
                },
                evidence=[
                    KREvidence(
                        source_id=default_source.source_id,
                        uri=default_source.uri,
                        excerpt=node.summary,
                        extractor_name="kshard",
                        extracted_at=created_dt,
                        extraction_confidence=0.9,
                    )
                ],
            )
        )

    claims: list[KRClaim] = []
    relations: list[KRRelation] = []
    nodes_by_id = {n.id: n for n in bundle.nodes}

    for edge in bundle.edges:
        edge_evidences: list[KREvidence] = []
        primary_src_doc = default_source
        for model_name in edge.sources:
            src_doc = sources_by_model.get(model_name)
            if src_doc is None:
                sid = f"src-{sanitize_kr_layer_id(model_name)}"
                src_doc = KRSourceDocument(
                    source_id=sid,
                    uri=f"kshard://{manifest.shard_id}/source/{model_name}",
                    source_type=KRSourceType.AGENT,
                    title=f"{manifest.title} :: {model_name}",
                    author=model_name,
                    fetched_at=created_dt,
                    content=f"kshard source {model_name}",
                    trust_weight=0.85,
                    metadata={
                        "model_id": model_name,
                        "quantization": "unknown",
                        "role": "extractor",
                    },
                )
                sources_by_model[model_name] = src_doc
            primary_src_doc = src_doc
            edge_evidences.append(
                KREvidence(
                    source_id=src_doc.source_id,
                    uri=src_doc.uri,
                    excerpt=edge.evidence,
                    extractor_name=model_name,
                    extracted_at=created_dt,
                    extraction_confidence=edge.confidence,
                )
            )

        reliability = (
            KRReliabilityRating.VERIFIED
            if edge.consensus_count >= 2
            else KRReliabilityRating.LIKELY_TRUE
        )
        src_lbl = nodes_by_id[edge.src].label
        dst_lbl = nodes_by_id[edge.dst].label

        claims.append(
            KRClaim(
                claim_id=f"claim-{edge.id}",
                statement=edge.evidence,
                category=manifest.domain,
                tags=[manifest.ontology, edge.rel.value, manifest.shard_id],
                contextual_notes=f"{src_lbl} --[{edge.rel.value}]--> {dst_lbl} (consensus={edge.consensus_count})",
                recorded_at=created_dt,
                updated_at=created_dt,
                reliability=reliability,
                source_id=primary_src_doc.source_id,
                source_title=primary_src_doc.title,
                author_creator=primary_src_doc.author,
                url_reference=primary_src_doc.uri,
                confidence=edge.confidence,
                subject_id=edge.src,
                predicate=edge.rel.value,
                object_id=edge.dst,
                evidence=edge_evidences,
                needs_review=edge.consensus_count < 2,
            )
        )
        relations.append(
            KRRelation(
                relation_id=edge.id,
                source_id=edge.src,
                target_id=edge.dst,
                relation_type=edge.rel.value,
                confidence=edge.confidence,
                weight=float(edge.consensus_count),
                evidence=edge_evidences,
                attributes={
                    "consensus_count": edge.consensus_count,
                    "sources": list(edge.sources),
                    "evidence_text": edge.evidence,
                },
            )
        )

    cfg_hash = hashlib.sha256(
        f"{manifest.shard_id}|{manifest.version}|{manifest.checksums.edges_jsonl}".encode()
    ).hexdigest()[:16]

    layer = KRKnowledgeLayer(
        layer_id=layer_id,
        name=manifest.title,
        version=manifest.version,
        tier=tier,
        created_at=created_dt,
        pipeline_config_hash=cfg_hash,
        stats={
            "kshard_spec_version": manifest.spec_version,
            "kshard_shard_id": manifest.shard_id,
            "domain": manifest.domain,
            "ontology": manifest.ontology,
            "license": manifest.license,
            "n_entities": len(entities),
            "n_relations": len(relations),
            "n_claims": len(claims),
        },
        description=f"KnowledgeReduce v1.6.1 export of .kshard bundle {manifest.shard_id} ({manifest.title}).",
    )
    out = KRLayerData(
        layer=layer,
        sources=list(sources_by_model.values()),
        entities=entities,
        claims=claims,
        relations=relations,
    )
    integrity_errors = validate_kr_layer_integrity(out, label=manifest.shard_id)
    if integrity_errors:
        raise KRShardFormatError(
            f"Exported KRLayerData failed referential integrity: {integrity_errors[0]}"
        )
    return out


def export_kr_json(
    layer_data: KRLayerData,
    output_path: Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Export `layer_data` as a KnowledgeReduce v1.6.1 JSON file (`schema_version='1.0'`)."""
    target = (
        ensure_within_base(output_path, base_dir) if base_dir is not None else output_path.resolve()
    )
    payload: dict[str, Any] = {
        "schema_version": KR_SHARD_SCHEMA_VERSION,
        "layer_data": layer_data.model_dump(mode="json"),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return target


def import_kr_json(
    input_path: Path,
    *,
    base_dir: Path | None = None,
) -> KRLayerData:
    """Import and validate a KnowledgeReduce v1.6.1 / BeliefAudit JSON shard."""
    source = (
        ensure_within_base(input_path, base_dir) if base_dir is not None else input_path.resolve()
    )
    if not source.is_file():
        raise KRShardFormatError(f"KnowledgeReduce JSON shard not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise KRShardFormatError(f"Malformed JSON in {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise KRShardFormatError(f"Expected JSON object in {source}")
    if payload.get("schema_version") != KR_SHARD_SCHEMA_VERSION:
        raise KRShardFormatError(
            f"Unsupported schema_version {payload.get('schema_version')!r} (expected {KR_SHARD_SCHEMA_VERSION!r})"
        )
    if "layer_data" not in payload:
        raise KRShardFormatError(f"Missing 'layer_data' key in {source}")
    try:
        return KRLayerData.model_validate(payload["layer_data"])
    except ValidationError as exc:
        raise KRShardFormatError(f"Invalid KRLayerData in {source}: {exc}") from exc


def _write_model_shards(
    items: Sequence[BaseModel],
    prefix: str,
    shard_size: int,
    out_dir: Path,
) -> list[str]:
    shard_files: list[str] = []
    if not items:
        return shard_files
    for idx, start in enumerate(range(0, len(items), shard_size), start=1):
        filename = f"{prefix}_{idx:05d}.jsonl"
        chunk = items[start : start + shard_size]
        lines = [item.model_dump_json() for item in chunk]
        (out_dir / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
        shard_files.append(filename)
    return shard_files


def _read_model_shards(
    filenames: list[str],
    model_cls: type[TModel],
    in_dir: Path,
) -> list[TModel]:
    records: list[TModel] = []
    for fname in filenames:
        shard_path = ensure_within_base(in_dir / fname, in_dir)
        if not shard_path.is_file():
            raise KRShardFormatError(f"Missing shard file referenced in manifest: {shard_path}")
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                try:
                    records.append(model_cls.model_validate_json(stripped))
                except ValidationError as exc:
                    raise KRShardFormatError(
                        f"Invalid {model_cls.__name__} record in {shard_path}: {exc}"
                    ) from exc
    return records


def export_kr_sharded(
    layer_data: KRLayerData,
    output_dir: Path,
    *,
    shard_size: int = 100,
    base_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Export `layer_data` as zero-padded JSONL shards plus `manifest.json`."""
    if shard_size < 1:
        raise KRShardFormatError(f"shard_size must be >= 1 (got {shard_size})")
    target_dir = (
        ensure_within_base(output_dir, base_dir) if base_dir is not None else output_dir.resolve()
    )
    if target_dir.exists():
        if not overwrite:
            raise KRShardFormatError(
                f"Output directory {target_dir} already exists (pass overwrite=True)"
            )
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    shards: dict[str, list[str]] = {
        "sources": _write_model_shards(layer_data.sources, "sources", shard_size, target_dir),
        "entities": _write_model_shards(layer_data.entities, "entities", shard_size, target_dir),
        "claims": _write_model_shards(layer_data.claims, "claims", shard_size, target_dir),
        "relations": _write_model_shards(layer_data.relations, "relations", shard_size, target_dir),
        "conflicts": _write_model_shards(layer_data.conflicts, "conflicts", shard_size, target_dir),
    }
    manifest: dict[str, Any] = {
        "schema_version": KR_SHARD_SCHEMA_VERSION,
        "shard_size": shard_size,
        "layer": layer_data.layer.model_dump(mode="json"),
        "counts": {
            "sources": len(layer_data.sources),
            "entities": len(layer_data.entities),
            "claims": len(layer_data.claims),
            "relations": len(layer_data.relations),
            "conflicts": len(layer_data.conflicts),
        },
        "shards": shards,
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return target_dir


def import_kr_sharded(
    input_dir: Path,
    *,
    base_dir: Path | None = None,
) -> KRLayerData:
    """Reconstruct `KRLayerData` from a KnowledgeReduce / BeliefAudit sharded JSONL directory."""
    source_dir = (
        ensure_within_base(input_dir, base_dir) if base_dir is not None else input_dir.resolve()
    )
    manifest_path = source_dir / "manifest.json"
    if not manifest_path.is_file():
        raise KRShardFormatError(f"Sharded export manifest.json not found in {source_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise KRShardFormatError(f"Malformed manifest.json in {source_dir}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != KR_SHARD_SCHEMA_VERSION:
        raise KRShardFormatError("Unsupported or missing sharded schema_version")
    shards = manifest.get("shards")
    if not isinstance(shards, dict):
        raise KRShardFormatError(f"Missing 'shards' mapping in {manifest_path}")
    try:
        layer = KRKnowledgeLayer.model_validate(manifest["layer"])
    except (KeyError, ValidationError) as exc:
        raise KRShardFormatError(f"Invalid layer metadata in {manifest_path}: {exc}") from exc

    return KRLayerData(
        layer=layer,
        sources=_read_model_shards(list(shards.get("sources", [])), KRSourceDocument, source_dir),
        entities=_read_model_shards(list(shards.get("entities", [])), KREntity, source_dir),
        claims=_read_model_shards(list(shards.get("claims", [])), KRClaim, source_dir),
        relations=_read_model_shards(list(shards.get("relations", [])), KRRelation, source_dir),
        conflicts=_read_model_shards(
            list(shards.get("conflicts", [])), KRConflictRecord, source_dir
        ),
    )


def load_kr_layer_auto(
    input_path: Path,
    *,
    base_dir: Path | None = None,
) -> KRLayerData:
    """Auto-detect and load a KnowledgeReduce / BeliefAudit single-file JSON or sharded directory."""
    resolved = (
        ensure_within_base(input_path, base_dir) if base_dir is not None else input_path.resolve()
    )
    if resolved.is_dir():
        return import_kr_sharded(resolved)
    return import_kr_json(resolved)


def kr_layer_to_kshard(
    layer_data: KRLayerData,
    out_dir: Path,
    *,
    shard_id: str | None = None,
    domain: str | None = None,
    include_flagged: bool = False,
    target_eval_probes: int = 30,
    seed: int = 42,
    base_dir: Path | None = None,
) -> ShardBundle:
    """Import a KnowledgeReduce v1.6.1 or BeliefAudit `KRLayerData` into a validated `.kshard` bundle."""
    stats = layer_data.layer.stats
    derived_shard_id = shard_id or str(
        stats.get("kshard_shard_id")
        or f"kr.{re.sub(r'[^a-z0-9._-]+', '-', layer_data.layer.layer_id.lower()).strip('._-')}"
    )
    validate_shard_id(derived_shard_id)

    resolved_domain = domain or str(stats.get("domain") or "knowledge-reduce")
    raw_ver = layer_data.layer.version.lstrip("v")
    semver = raw_ver if re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", raw_ver) else "1.0.0"

    # 1. Map entities -> canonical snake_case ShardNodes
    ent_id_to_node_id: dict[str, str] = {}
    nodes_by_id: dict[str, ShardNode] = {}

    for ent in layer_data.entities:
        try:
            cand_id = to_snake_case_id(ent.entity_id)
        except ValueError:
            cand_id = to_snake_case_id(ent.canonical_name)

        unique_id = cand_id
        suffix = 2
        while unique_id in nodes_by_id:
            unique_id = f"{cand_id}_{suffix}"
            suffix += 1

        ent_id_to_node_id[ent.entity_id] = unique_id
        summary_attr = ent.attributes.get("summary")
        if isinstance(summary_attr, str) and summary_attr.strip():
            summary = summary_attr.strip()
        elif ent.evidence and ent.evidence[0].excerpt.strip():
            summary = ent.evidence[0].excerpt.strip()
        else:
            summary = f"{ent.canonical_name} ({ent.entity_type}) imported from KnowledgeReduce layer {layer_data.layer.layer_id}."

        nodes_by_id[unique_id] = ShardNode(
            id=unique_id,
            type=_map_kr_entity_type(ent.entity_type, ent.attributes),
            label=ent.canonical_name,
            aliases=[a for a in ent.aliases if a != ent.canonical_name],
            summary=summary,
        )

    # Map source_id -> provenance model/author label
    src_author_by_id: dict[str, str] = {}
    source_entries: list[SourceEntry] = []
    seen_source_models: set[str] = set()
    for sdoc in layer_data.sources:
        model_label = str(
            sdoc.metadata.get("model_id") or sdoc.author or sdoc.title or sdoc.source_id
        ).strip()
        src_author_by_id[sdoc.source_id] = model_label
        if model_label not in seen_source_models:
            seen_source_models.add(model_label)
            quant = str(sdoc.metadata.get("quantization") or "KR_v1.6.1")
            role = str(sdoc.metadata.get("role") or "importer")
            source_entries.append(SourceEntry(model_id=model_label, quantization=quant, role=role))
    if not source_entries:
        source_entries.append(
            SourceEntry(
                model_id=f"kr:{layer_data.layer.layer_id}",
                quantization="KR_v1.6.1",
                role="importer",
            )
        )

    # Index claims by (subject_id, predicate, object_id) for rich evidence lookup
    claim_by_triple: dict[tuple[str, str, str], KRClaim] = {}
    for cl in layer_data.claims:
        if cl.needs_review and not include_flagged:
            continue
        if cl.subject_id and cl.predicate and cl.object_id:
            claim_by_triple[(cl.subject_id, cl.predicate, cl.object_id)] = cl

    # 2. Convert KRRelations -> ShardEdges (filtering needs_review unless include_flagged=True)
    edge_map: dict[tuple[str, RelationType, str], ShardEdge] = {}
    edge_counter = 0

    for rel in layer_data.relations:
        if bool(rel.attributes.get("needs_review")) and not include_flagged:
            continue
        u = ent_id_to_node_id.get(rel.source_id)
        v = ent_id_to_node_id.get(rel.target_id)
        if u is None or v is None or u == v:
            continue

        mapped_rel = _map_kr_predicate(rel.relation_type)
        triple_key = (u, mapped_rel, v)
        if triple_key in edge_map:
            continue

        matched_claim = claim_by_triple.get((rel.source_id, rel.relation_type, rel.target_id))
        ev_text = str(rel.attributes.get("evidence_text") or "").strip()
        if not ev_text and matched_claim is not None:
            ev_text = matched_claim.statement.strip()
        if not ev_text and rel.evidence and rel.evidence[0].excerpt.strip():
            ev_text = rel.evidence[0].excerpt.strip()
        if not ev_text:
            ev_text = f"{nodes_by_id[u].label} {mapped_rel.value.lower().replace('_', ' ')} {nodes_by_id[v].label}."

        raw_sources = rel.attributes.get("sources")
        if isinstance(raw_sources, list) and raw_sources:
            edge_sources = [str(s) for s in raw_sources if str(s).strip()]
        elif rel.evidence:
            edge_sources = sorted(
                {
                    src_author_by_id.get(ev.source_id, ev.extractor_name)
                    for ev in rel.evidence
                    if ev.source_id or ev.extractor_name
                }
            )
        else:
            edge_sources = [source_entries[0].model_id]

        raw_consensus = rel.attributes.get("consensus_count")
        consensus_cnt = (
            int(raw_consensus)
            if isinstance(raw_consensus, int) and raw_consensus >= 1
            else max(1, round(rel.weight), len(edge_sources))
        )

        edge_counter += 1
        edge_map[triple_key] = ShardEdge(
            id=f"edge_{edge_counter:04d}",
            src=u,
            rel=mapped_rel,
            dst=v,
            confidence=round(min(1.0, max(0.0, rel.confidence)), 4),
            consensus_count=consensus_cnt,
            sources=edge_sources,
            evidence=ev_text,
        )

    # 3. Also materialize grounded KRClaims that were not already represented as KRRelations
    for cl in layer_data.claims:
        if cl.needs_review and not include_flagged:
            continue
        if cl.subject_id is None or cl.predicate is None:
            continue
        u = ent_id_to_node_id.get(cl.subject_id)
        if u is None:
            continue

        claim_dst: str | None = None
        if cl.object_id is not None:
            claim_dst = ent_id_to_node_id.get(cl.object_id)
        elif cl.object_literal is not None and cl.object_literal.strip():
            lit_label = cl.object_literal.strip()
            lit_slug = to_snake_case_id(f"stance_{lit_label}")
            if lit_slug not in nodes_by_id:
                nodes_by_id[lit_slug] = ShardNode(
                    id=lit_slug,
                    type=NodeType.CONCEPT,
                    label=lit_label,
                    aliases=[],
                    summary=f"Canonical claim value '{lit_label}' from layer {layer_data.layer.layer_id}.",
                )
            claim_dst = lit_slug

        if claim_dst is None or u == claim_dst:
            continue

        mapped_rel = _map_kr_predicate(cl.predicate)
        triple_key = (u, mapped_rel, claim_dst)
        if triple_key in edge_map:
            continue

        edge_counter += 1
        src_name = src_author_by_id.get(
            cl.source_id, cl.author_creator or source_entries[0].model_id
        )
        edge_map[triple_key] = ShardEdge(
            id=f"edge_{edge_counter:04d}",
            src=u,
            rel=mapped_rel,
            dst=claim_dst,
            confidence=round(min(1.0, max(0.0, cl.confidence)), 4),
            consensus_count=2 if cl.reliability >= KRReliabilityRating.VERIFIED else 1,
            sources=[src_name],
            evidence=cl.statement.strip(),
        )

    edges = list(edge_map.values())
    if not edges:
        raise KRShardFormatError(
            f"Layer {layer_data.layer.layer_id!r} yielded zero valid non-flagged edges for .kshard conversion"
        )

    connected_ids = {e.src for e in edges} | {e.dst for e in edges}
    active_nodes = sorted(
        (n for nid, n in nodes_by_id.items() if nid in connected_ids),
        key=lambda n: n.id,
    )

    eval_probes, _ = generate_eval_probes(
        active_nodes,
        edges,
        config=EvalGenerationConfig(target_probes=target_eval_probes),
        client=None,
        model_id=None,
        seed=seed,
    )

    created_iso = (
        layer_data.layer.created_at.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    return write_shard_directory(
        out_dir,
        shard_id=derived_shard_id,
        title=layer_data.layer.name,
        domain=resolved_domain,
        ontology=CORE_SYSTEMS_ONTOLOGY_ID,
        version=semver,
        sources=source_entries,
        nodes=active_nodes,
        edges=edges,
        eval_probes=eval_probes,
        created_at=created_iso,
        base_dir=base_dir,
        require_no_orphans=True,
    )

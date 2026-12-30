"""Shard algebra: structural diffing (`kshard diff`) and multi-shard set composition (`kshard compose`)."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Any

from kshard.config import EvalGenerationConfig
from kshard.container import load_shard, write_shard_directory
from kshard.extract.eval_gen import generate_eval_probes
from kshard.models import ShardBundle, ShardEdge, ShardNode, SourceEntry, StrictModel
from kshard.ontology import NodeType, RelationType


class ShardComposeMode(StrEnum):
    """Supported set operations when composing 2+ `.kshard` bundles."""

    UNION = "union"
    INTERSECTION = "intersection"
    DIFFERENCE = "difference"


class PredicateConflict(StrictModel):
    """Pair of endpoints `(src, dst)` linked by differing predicate sets across two shards."""

    src: str
    dst: str
    left_relations: list[str]
    right_relations: list[str]


class ShardDiffReport(StrictModel):
    """Structural & confidence comparison between two `.kshard` bundles."""

    left_shard_id: str
    right_shard_id: str
    left_version: str
    right_version: str
    shared_nodes: list[str]
    added_nodes: list[str]
    removed_nodes: list[str]
    shared_edge_count: int
    added_edges: list[dict[str, Any]]
    removed_edges: list[dict[str, Any]]
    confidence_shifts: list[dict[str, Any]]
    predicate_conflicts: list[PredicateConflict]


def diff_shards(
    left_path: Path,
    right_path: Path,
    *,
    min_confidence_delta: float = 0.05,
) -> ShardDiffReport:
    """Compare `right_path` against baseline `left_path` and report node, edge, and confidence deltas."""
    left = load_shard(left_path)
    right = load_shard(right_path)

    left_node_ids = {n.id for n in left.nodes}
    right_node_ids = {n.id for n in right.nodes}

    shared_nodes = sorted(left_node_ids & right_node_ids)
    added_nodes = sorted(right_node_ids - left_node_ids)
    removed_nodes = sorted(left_node_ids - right_node_ids)

    left_edges = {(e.src, e.rel.value, e.dst): e for e in left.edges}
    right_edges = {(e.src, e.rel.value, e.dst): e for e in right.edges}

    shared_keys = sorted(set(left_edges.keys()) & set(right_edges.keys()))
    added_keys = sorted(set(right_edges.keys()) - set(left_edges.keys()))
    removed_keys = sorted(set(left_edges.keys()) - set(right_edges.keys()))

    confidence_shifts: list[dict[str, Any]] = []
    for key in shared_keys:
        le = left_edges[key]
        re = right_edges[key]
        delta = round(re.confidence - le.confidence, 4)
        if abs(delta) >= min_confidence_delta:
            confidence_shifts.append(
                {
                    "src": key[0],
                    "rel": key[1],
                    "dst": key[2],
                    "left_confidence": le.confidence,
                    "right_confidence": re.confidence,
                    "delta": delta,
                }
            )

    left_by_pair: dict[tuple[str, str], set[str]] = {}
    for s, r, d in left_edges:
        left_by_pair.setdefault((s, d), set()).add(r)
    right_by_pair: dict[tuple[str, str], set[str]] = {}
    for s, r, d in right_edges:
        right_by_pair.setdefault((s, d), set()).add(r)

    conflicts: list[PredicateConflict] = []
    for pair in sorted(set(left_by_pair.keys()) & set(right_by_pair.keys())):
        l_rels = sorted(left_by_pair[pair])
        r_rels = sorted(right_by_pair[pair])
        if l_rels != r_rels:
            conflicts.append(
                PredicateConflict(
                    src=pair[0],
                    dst=pair[1],
                    left_relations=l_rels,
                    right_relations=r_rels,
                )
            )

    return ShardDiffReport(
        left_shard_id=left.manifest.shard_id,
        right_shard_id=right.manifest.shard_id,
        left_version=left.manifest.version,
        right_version=right.manifest.version,
        shared_nodes=shared_nodes,
        added_nodes=added_nodes,
        removed_nodes=removed_nodes,
        shared_edge_count=len(shared_keys),
        added_edges=[
            {"src": s, "rel": r, "dst": d, "confidence": right_edges[(s, r, d)].confidence}
            for s, r, d in added_keys
        ],
        removed_edges=[
            {"src": s, "rel": r, "dst": d, "confidence": left_edges[(s, r, d)].confidence}
            for s, r, d in removed_keys
        ],
        confidence_shifts=confidence_shifts,
        predicate_conflicts=conflicts,
    )


def render_shard_diff_markdown(report: ShardDiffReport) -> str:
    """Render a human-readable Markdown summary for a `ShardDiffReport`."""
    lines = [
        f"# `.kshard` Diff: `{report.left_shard_id}` (v{report.left_version}) -> `{report.right_shard_id}` (v{report.right_version})",
        "",
        f"- **Shared Nodes:** `{len(report.shared_nodes)}` | **Added Nodes:** `{len(report.added_nodes)}` | **Removed Nodes:** `{len(report.removed_nodes)}`",
        f"- **Shared Edges:** `{report.shared_edge_count}` | **Added Edges:** `{len(report.added_edges)}` | **Removed Edges:** `{len(report.removed_edges)}`",
        f"- **Confidence Shifts:** `{len(report.confidence_shifts)}` | **Predicate Conflicts:** `{len(report.predicate_conflicts)}`",
        "",
    ]
    if report.added_nodes:
        lines.append(f"## Added Nodes ({len(report.added_nodes)})")
        lines.append(", ".join(f"`{nid}`" for nid in report.added_nodes[:40]))
        lines.append("")
    if report.removed_nodes:
        lines.append(f"## Removed Nodes ({len(report.removed_nodes)})")
        lines.append(", ".join(f"`{nid}`" for nid in report.removed_nodes[:40]))
        lines.append("")
    if report.predicate_conflicts:
        lines.append("## Predicate Conflicts")
        for c in report.predicate_conflicts[:25]:
            lines.append(
                f"- `{c.src}` -> `{c.dst}`: left={c.left_relations} vs right={c.right_relations}"
            )
        lines.append("")
    return "\n".join(lines)


def compose_shards(
    shard_paths: list[Path],
    out_dir: Path,
    *,
    shard_id: str,
    title: str | None = None,
    domain: str | None = None,
    mode: ShardComposeMode = ShardComposeMode.UNION,
    target_eval_probes: int = 50,
    seed: int = 42,
    base_dir: Path | None = None,
) -> ShardBundle:
    """Compose 2+ `.kshard` bundles via `union`, `intersection`, or `difference` into a validated shard."""
    if len(shard_paths) < 2:
        raise ValueError("compose_shards requires at least 2 input shards")

    bundles = [load_shard(p) for p in shard_paths]
    ontologies = {b.manifest.ontology for b in bundles}
    if len(ontologies) != 1:
        raise ValueError(
            f"Cannot compose shards across mismatched ontologies: {sorted(ontologies)}"
        )
    ontology = next(iter(ontologies))

    # 1. Merge node definitions by canonical snake_case ID
    nodes_grouped: dict[str, list[ShardNode]] = {}
    for bundle in bundles:
        for node in bundle.nodes:
            nodes_grouped.setdefault(node.id, []).append(node)

    merged_nodes_by_id: dict[str, ShardNode] = {}
    for nid, group in nodes_grouped.items():
        type_counts: Counter[NodeType] = Counter(n.type for n in group)
        best_type = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0].value))[0][0]
        label_counts: Counter[str] = Counter(n.label for n in group)
        best_label = sorted(label_counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
        best_summary = sorted((n.summary for n in group), key=lambda s: (-len(s), s))[0]
        aliases: set[str] = set()
        for n in group:
            aliases.add(n.label)
            aliases.update(n.aliases)
        aliases.discard(best_label)
        merged_nodes_by_id[nid] = ShardNode(
            id=nid,
            type=best_type,
            label=best_label,
            aliases=sorted(a for a in aliases if a.strip()),
            summary=best_summary,
        )

    # 2. Apply edge set algebra over `(src, RelationType, dst)` keys
    per_shard_edges: list[dict[tuple[str, RelationType, str], ShardEdge]] = [
        {(e.src, e.rel, e.dst): e for e in b.edges} for b in bundles
    ]

    if mode == ShardComposeMode.UNION:
        selected_keys = sorted(set().union(*(d.keys() for d in per_shard_edges)))
    elif mode == ShardComposeMode.INTERSECTION:
        common = set(per_shard_edges[0].keys())
        for d in per_shard_edges[1:]:
            common &= set(d.keys())
        selected_keys = sorted(common)
    else:
        diff_set = set(per_shard_edges[0].keys())
        for d in per_shard_edges[1:]:
            diff_set -= set(d.keys())
        selected_keys = sorted(diff_set)

    if not selected_keys:
        raise ValueError(f"Composing shards with mode={mode.value!r} produced zero surviving edges")

    composed_edges: list[ShardEdge] = []
    active_node_ids: set[str] = set()
    for idx, key in enumerate(selected_keys, start=1):
        instances = [d[key] for d in per_shard_edges if key in d]
        combined_sources = sorted({src for inst in instances for src in inst.sources})
        mean_conf = round(sum(inst.confidence for inst in instances) / len(instances), 4)
        best_ev = sorted((inst.evidence for inst in instances), key=lambda ev: (-len(ev), ev))[0]
        max_prev_consensus = max(inst.consensus_count for inst in instances)
        consensus_val = max(max_prev_consensus, len(combined_sources))

        composed_edges.append(
            ShardEdge(
                id=f"edge_{idx:04d}",
                src=key[0],
                rel=key[1],
                dst=key[2],
                confidence=min(1.0, max(0.0, mean_conf)),
                consensus_count=consensus_val,
                sources=combined_sources,
                evidence=best_ev,
            )
        )
        active_node_ids.add(key[0])
        active_node_ids.add(key[2])

    active_nodes = [merged_nodes_by_id[nid] for nid in sorted(active_node_ids)]

    # 3. Combine provenance sources & synthesize fresh eval probes
    seen_prov: set[tuple[str, str, str]] = set()
    combined_prov: list[SourceEntry] = []
    for b in bundles:
        for s in b.manifest.sources:
            pkey = (s.model_id, s.quantization, s.role)
            if pkey not in seen_prov:
                seen_prov.add(pkey)
                combined_prov.append(s)

    eval_probes, _ = generate_eval_probes(
        active_nodes,
        composed_edges,
        config=EvalGenerationConfig(target_probes=target_eval_probes),
        client=None,
        model_id=None,
        seed=seed,
    )

    resolved_title = title or f"Composed ({mode.value}): " + " + ".join(
        b.manifest.title for b in bundles
    )
    resolved_domain = domain or bundles[0].manifest.domain

    return write_shard_directory(
        out_dir,
        shard_id=shard_id,
        title=resolved_title,
        domain=resolved_domain,
        ontology=ontology,
        sources=combined_prov,
        nodes=active_nodes,
        edges=composed_edges,
        eval_probes=eval_probes,
        base_dir=base_dir,
        require_no_orphans=True,
    )

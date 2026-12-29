"""Stage 2b: Edge remapping, cross-model consensus scoring, and orphan pruning."""

from __future__ import annotations

from dataclasses import dataclass, field

from kshard.extract.prober import RawConceptExtraction, normalize_concept_key
from kshard.models import ShardEdge, ShardNode
from kshard.ontology import RelationType


@dataclass
class _EdgeAccumulator:
    src: str
    rel: RelationType
    dst: str
    models: set[str] = field(default_factory=set)
    mention_count: int = 0
    confidences: list[float] = field(default_factory=list)
    evidences: list[str] = field(default_factory=list)


def build_consensus_graph(
    extractions_by_model: dict[str, list[RawConceptExtraction]],
    canonical_nodes: list[ShardNode],
    raw_to_canonical: dict[tuple[str, str], str],
    *,
    min_consensus_count: int = 2,
) -> tuple[list[ShardNode], list[ShardEdge]]:
    """Remap raw edges, apply cross-model consensus promotion, and prune orphan nodes."""
    grouped: dict[tuple[str, RelationType, str], _EdgeAccumulator] = {}

    for model_id, steps in sorted(extractions_by_model.items()):
        for ext in steps:
            for rel_item in ext.relations:
                src_id = raw_to_canonical.get((model_id, normalize_concept_key(rel_item.src_label)))
                dst_id = raw_to_canonical.get((model_id, normalize_concept_key(rel_item.dst_label)))
                if src_id is None or dst_id is None or src_id == dst_id:
                    continue

                key = (src_id, rel_item.rel, dst_id)
                acc = grouped.get(key)
                if acc is None:
                    acc = _EdgeAccumulator(src=src_id, rel=rel_item.rel, dst=dst_id)
                    grouped[key] = acc
                acc.models.add(model_id)
                acc.mention_count += 1
                acc.confidences.append(rel_item.confidence)
                acc.evidences.append(rel_item.evidence.strip())

    single_model_mode = len(extractions_by_model) == 1
    promoted: list[_EdgeAccumulator] = []
    for acc in grouped.values():
        if single_model_mode:
            # Single-model debug fallback: require self-consistency mentions >= min(min_consensus_count, 1)
            # (or >= 3 if explicitly configured with min_consensus_count >= 3 in single-model debug)
            required_mentions = 3 if min_consensus_count >= 3 else 1
            if acc.mention_count >= required_mentions:
                promoted.append(acc)
        elif len(acc.models) >= min_consensus_count:
            promoted.append(acc)

    promoted.sort(
        key=lambda a: (
            -len(a.models),
            -(sum(a.confidences) / len(a.confidences)),
            a.src,
            a.rel.value,
            a.dst,
        )
    )

    edges: list[ShardEdge] = []
    active_node_ids: set[str] = set()
    for idx, acc in enumerate(promoted, start=1):
        mean_conf = sum(acc.confidences) / len(acc.confidences)
        best_evidence = sorted(acc.evidences, key=lambda e: (-len(e), e))[0]
        consensus_val = acc.mention_count if single_model_mode else len(acc.models)
        edges.append(
            ShardEdge(
                id=f"edge_{idx:04d}",
                src=acc.src,
                rel=acc.rel,
                dst=acc.dst,
                confidence=round(min(1.0, max(0.0, mean_conf)), 4),
                consensus_count=max(1, consensus_val),
                sources=sorted(acc.models),
                evidence=best_evidence,
            )
        )
        active_node_ids.add(acc.src)
        active_node_ids.add(acc.dst)

    pruned_nodes = [node for node in canonical_nodes if node.id in active_node_ids]
    pruned_nodes.sort(key=lambda n: n.id)
    return pruned_nodes, edges

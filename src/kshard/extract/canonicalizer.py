"""Stage 2a: Embedding clustering + optional LLM-judge entity canonicalization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from kshard.extract.prober import RawConceptExtraction, normalize_concept_key
from kshard.llm_client import ChatClient, EmbeddingClient
from kshard.models import ShardNode
from kshard.ontology import NodeType, to_snake_case_id


@dataclass
class _CandidateRecord:
    """Aggregated raw mentions for a `(model_id, norm_key)` or unique concept surface."""

    norm_key: str
    slug: str
    labels: list[str] = field(default_factory=list)
    types: list[NodeType] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    aliases: set[str] = field(default_factory=set)
    model_keys: set[tuple[str, str]] = field(default_factory=set)

    @property
    def primary_label(self) -> str:
        counts = Counter(self.labels)
        return sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]

    @property
    def primary_summary(self) -> str:
        return sorted(self.summaries, key=lambda s: (-len(s), s))[0]


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, idx: int) -> int:
        while self.parent[idx] != idx:
            self.parent[idx] = self.parent[self.parent[idx]]
            idx = self.parent[idx]
        return idx

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _judge_concepts_identical(
    client: ChatClient,
    model_id: str,
    left: _CandidateRecord,
    right: _CandidateRecord,
) -> bool:
    """Fail-closed binary LLM equivalence check for ambiguous `[low, high)` cosine pairs."""
    system_prompt = (
        "You are a technical ontology deduplication judge. "
        'Decide if Concept A and Concept B refer to the EXACT same technical entity. Return JSON: {"identical": true|false}.'
    )
    user_prompt = (
        f"Concept A: {left.primary_label} — {left.primary_summary}\n"
        f"Concept B: {right.primary_label} — {right.primary_summary}"
    )
    try:
        resp = client.generate_json(
            model=model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=128,
        )
        return bool(resp.get("identical") is True)
    except (ValueError, KeyError):
        return False


def canonicalize_nodes(
    extractions_by_model: dict[str, list[RawConceptExtraction]],
    *,
    embedder: EmbeddingClient,
    similarity_threshold: float = 0.88,
    llm_judge_low_threshold: float = 0.82,
    enable_llm_judge: bool = True,
    judge_client: ChatClient | None = None,
    judge_model: str | None = None,
) -> tuple[list[ShardNode], dict[tuple[str, str], str]]:
    """Cluster raw nodes across source models into canonical `ShardNode`s."""
    by_norm: dict[str, _CandidateRecord] = {}

    def _ingest(
        model_id: str,
        label: str,
        ntype: NodeType,
        summary: str,
        extra_aliases: list[str] | None = None,
    ) -> None:
        norm = normalize_concept_key(label)
        slug = to_snake_case_id(label)
        rec = by_norm.get(norm)
        if rec is None:
            rec = _CandidateRecord(norm_key=norm, slug=slug)
            by_norm[norm] = rec
        rec.labels.append(label.strip())
        rec.types.append(ntype)
        rec.summaries.append(summary.strip())
        rec.model_keys.add((model_id, norm))
        if extra_aliases:
            for al in extra_aliases:
                if al.strip():
                    rec.aliases.add(al.strip())

    for model_id, steps in sorted(extractions_by_model.items()):
        for ext in steps:
            _ingest(
                model_id,
                ext.concept,
                ext.concept_type,
                ext.concept_summary,
                ext.aliases,
            )
            for rel in ext.relations:
                _ingest(model_id, rel.src_label, rel.src_type, rel.src_summary)
                _ingest(model_id, rel.dst_label, rel.dst_type, rel.dst_summary)

    candidates = [by_norm[k] for k in sorted(by_norm.keys())]
    if not candidates:
        return [], {}

    texts = [f"{c.primary_label}: {c.primary_summary}" for c in candidates]
    emb_matrix = embedder.embed_texts(texts)
    sim_matrix = emb_matrix @ emb_matrix.T

    uf = _UnionFind(len(candidates))
    n_cands = len(candidates)
    for i in range(n_cands):
        for j in range(i + 1, n_cands):
            if candidates[i].slug == candidates[j].slug:
                uf.union(i, j)
                continue
            sim = float(sim_matrix[i, j])
            if sim >= similarity_threshold or (
                enable_llm_judge
                and judge_client is not None
                and judge_model is not None
                and llm_judge_low_threshold <= sim < similarity_threshold
                and _judge_concepts_identical(
                    judge_client, judge_model, candidates[i], candidates[j]
                )
            ):
                uf.union(i, j)

    clusters: dict[int, list[_CandidateRecord]] = {}
    for idx, cand in enumerate(candidates):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(cand)

    canonical_nodes: list[ShardNode] = []
    raw_to_canonical: dict[tuple[str, str], str] = {}
    used_ids: set[str] = set()

    for root in sorted(clusters.keys()):
        members = clusters[root]
        all_labels = [lbl for m in members for lbl in m.labels]
        all_types = [nt for m in members for nt in m.types]
        all_summaries = [sm for m in members for sm in m.summaries]

        label_counts = Counter(all_labels)
        canonical_label = sorted(label_counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[
            0
        ][0]
        type_counts = Counter(all_types)
        canonical_type = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0].value))[0][0]
        canonical_summary = sorted(all_summaries, key=lambda s: (-len(s), s))[0]

        base_id = to_snake_case_id(canonical_label)
        node_id = base_id
        suffix = 2
        while node_id in used_ids:
            node_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(node_id)

        alias_set: set[str] = set()
        for m in members:
            alias_set.update(m.labels)
            alias_set.update(m.aliases)
            for mk in m.model_keys:
                raw_to_canonical[mk] = node_id
        alias_set.discard(canonical_label)
        sorted_aliases = sorted(a for a in alias_set if a.strip())

        canonical_nodes.append(
            ShardNode(
                id=node_id,
                type=canonical_type,
                label=canonical_label,
                aliases=sorted_aliases,
                summary=canonical_summary,
            )
        )

    canonical_nodes.sort(key=lambda n: n.id)
    return canonical_nodes, raw_to_canonical

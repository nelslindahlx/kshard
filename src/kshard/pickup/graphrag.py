"""Stage 4 (Pickup Mode A): Zero-training in-memory NetworkX + vector 2-hop GraphRAG retriever."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
from pydantic import Field

from kshard.container import load_shard
from kshard.llm_client import ChatClient, EmbeddingClient, Float32Matrix
from kshard.models import ShardBundle, ShardEdge, ShardNode, StrictModel

CHARS_PER_TOKEN_ESTIMATE = 4


class RetrievedSubgraph(StrictModel):
    """Serialized 2-hop subgraph context and provenance returned by `GraphRAGIndex`."""

    shard_ids: list[str]
    seed_node_ids: list[str]
    included_node_ids: list[str]
    included_edge_ids: list[str]
    context_block: str
    approx_tokens: int = Field(ge=0)


class GraphRAGResponse(StrictModel):
    """Target model response paired with retrieved `.kshard` subgraph metadata."""

    answer: str
    subgraph: RetrievedSubgraph


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN_ESTIMATE - 1) // CHARS_PER_TOKEN_ESTIMATE)


class GraphRAGIndex:
    """In-memory multi-edge directed knowledge graph and normalized float32 vector retriever."""

    def __init__(
        self,
        bundles: list[ShardBundle],
        *,
        embedder: EmbeddingClient,
    ) -> None:
        if not bundles:
            raise ValueError("GraphRAGIndex requires at least one ShardBundle")

        self.embedder = embedder
        self.shard_ids = [b.manifest.shard_id for b in bundles]
        self.graph: nx.MultiDiGraph[str] = nx.MultiDiGraph()
        self.nodes_by_id: dict[str, ShardNode] = {}
        self.edges_by_key: dict[tuple[str, str], ShardEdge] = {}

        for bundle in bundles:
            sid = bundle.manifest.shard_id
            for node in bundle.nodes:
                if node.id not in self.nodes_by_id:
                    self.nodes_by_id[node.id] = node
                    self.graph.add_node(node.id)
            for edge in bundle.edges:
                composite_id = f"{sid}:{edge.id}"
                self.edges_by_key[(sid, edge.id)] = edge
                self.graph.add_edge(
                    edge.src,
                    edge.dst,
                    key=composite_id,
                    edge_id=composite_id,
                    rel=edge.rel.value,
                    confidence=edge.confidence,
                    evidence=edge.evidence,
                )

        self._ordered_node_ids = sorted(self.nodes_by_id.keys())
        embed_inputs: list[str] = []
        for nid in self._ordered_node_ids:
            node = self.nodes_by_id[nid]
            alias_part = f" ({', '.join(node.aliases)})" if node.aliases else ""
            embed_inputs.append(f"{node.label}{alias_part}: {node.summary}")

        self._embeddings: Float32Matrix = (
            self.embedder.embed_texts(embed_inputs)
            if embed_inputs
            else np.zeros((0, 1), dtype=np.float32)
        )

    @classmethod
    def from_paths(
        cls,
        shard_paths: list[Path],
        *,
        embedder: EmbeddingClient,
    ) -> GraphRAGIndex:
        """Load one or more `.kshard` directories/archives and build a `GraphRAGIndex`."""
        bundles = [load_shard(p) for p in shard_paths]
        return cls(bundles, embedder=embedder)

    def retrieve_subgraph(
        self,
        user_prompt: str,
        *,
        top_k: int = 5,
        hops: int = 2,
        max_context_tokens: int = 1500,
    ) -> RetrievedSubgraph:
        """Embed `user_prompt`, select `top_k` seed nodes, and expand `hops` bidirectionally."""
        if not self._ordered_node_ids:
            header = f"[KNOWLEDGE SHARD: {', '.join(self.shard_ids)}]"
            return RetrievedSubgraph(
                shard_ids=self.shard_ids,
                seed_node_ids=[],
                included_node_ids=[],
                included_edge_ids=[],
                context_block=header,
                approx_tokens=_estimate_tokens(header),
            )

        q_vec = self.embedder.embed_texts([user_prompt])[0]
        scores = self._embeddings @ q_vec
        k = min(top_k, len(self._ordered_node_ids))
        ranked_indices = np.argsort(-scores)[:k]
        seed_ids = [self._ordered_node_ids[int(i)] for i in ranked_indices]

        # Bidirectional BFS up to `hops`, collecting incident edges ranked by (hop_distance, -confidence)
        visited_depth: dict[str, int] = {nid: 0 for nid in seed_ids}
        frontier = list(seed_ids)
        candidate_edges: dict[str, tuple[int, float, str, str, str, str]] = {}

        for current_hop in range(1, hops + 1):
            next_frontier: list[str] = []
            for nid in frontier:
                # Outgoing edges
                for _, dst, key, data in self.graph.out_edges(nid, keys=True, data=True):
                    eid = str(key)
                    conf = float(data["confidence"])
                    rel = str(data["rel"])
                    ev = str(data["evidence"])
                    prev = candidate_edges.get(eid)
                    if prev is None or current_hop < prev[0]:
                        candidate_edges[eid] = (current_hop, conf, nid, rel, dst, ev)
                    if dst not in visited_depth:
                        visited_depth[dst] = current_hop
                        next_frontier.append(dst)

                # Incoming edges (critical for reverse-direction reasoning)
                for src, _, key, data in self.graph.in_edges(nid, keys=True, data=True):
                    eid = str(key)
                    conf = float(data["confidence"])
                    rel = str(data["rel"])
                    ev = str(data["evidence"])
                    prev = candidate_edges.get(eid)
                    if prev is None or current_hop < prev[0]:
                        candidate_edges[eid] = (current_hop, conf, src, rel, nid, ev)
                    if src not in visited_depth:
                        visited_depth[src] = current_hop
                        next_frontier.append(src)
            frontier = next_frontier

        sorted_edges = sorted(
            candidate_edges.items(),
            key=lambda kv: (kv[1][0], -kv[1][1], kv[0]),
        )

        header = f"[KNOWLEDGE SHARD: {', '.join(self.shard_ids)}]"
        lines: list[str] = [header]
        used_tokens = _estimate_tokens(header)
        included_nodes: list[str] = []
        included_node_set: set[str] = set()
        included_edges: list[str] = []

        def _try_add_node(nid: str) -> bool:
            nonlocal used_tokens
            if nid in included_node_set:
                return True
            node = self.nodes_by_id[nid]
            line = f"- {node.label} ({node.type.value}): {node.summary}"
            cost = _estimate_tokens(line)
            if used_tokens + cost > max_context_tokens and included_nodes:
                return False
            lines.append(line)
            used_tokens += cost
            included_node_set.add(nid)
            included_nodes.append(nid)
            return True

        for sid in seed_ids:
            _try_add_node(sid)

        for eid, (_, _, src_id, rel_name, dst_id, evidence) in sorted_edges:
            src_node = self.nodes_by_id[src_id]
            dst_node = self.nodes_by_id[dst_id]
            edge_line = (
                f"- {src_node.label} --[{rel_name}]--> {dst_node.label} (evidence: {evidence})"
            )
            edge_cost = _estimate_tokens(edge_line)
            if used_tokens + edge_cost > max_context_tokens:
                break
            _try_add_node(src_id)
            _try_add_node(dst_id)
            if used_tokens + edge_cost > max_context_tokens:
                break
            lines.append(edge_line)
            used_tokens += edge_cost
            included_edges.append(eid)

        block = "\n".join(lines)
        return RetrievedSubgraph(
            shard_ids=self.shard_ids,
            seed_node_ids=seed_ids,
            included_node_ids=included_nodes,
            included_edge_ids=included_edges,
            context_block=block,
            approx_tokens=_estimate_tokens(block),
        )

    def query(
        self,
        user_prompt: str,
        *,
        chat_client: ChatClient,
        model_id: str,
        top_k: int = 5,
        hops: int = 2,
        max_context_tokens: int = 1500,
        max_output_tokens: int = 512,
    ) -> GraphRAGResponse:
        """Retrieve a 2-hop `.kshard` context block and answer `user_prompt` with `model_id`."""
        subgraph = self.retrieve_subgraph(
            user_prompt,
            top_k=top_k,
            hops=hops,
            max_context_tokens=max_context_tokens,
        )
        system_prompt = (
            "You are a precise systems engineering assistant. "
            "Ground your answer in the knowledge shard facts below whenever relevant, "
            "and answer concisely and accurately.\n\n"
            f"{subgraph.context_block}"
        )
        answer = chat_client.generate_text(
            model=model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=max_output_tokens,
        )
        return GraphRAGResponse(answer=answer, subgraph=subgraph)

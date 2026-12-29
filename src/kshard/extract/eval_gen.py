"""Stage 3: Bundled `eval.jsonl` probe sampler and holdout metadata generator."""

from __future__ import annotations

import random
from typing import Any

import networkx as nx

from kshard.config import EvalGenerationConfig
from kshard.llm_client import ChatClient
from kshard.models import EvalProbe, ProbeType, ShardEdge, ShardNode


def _enumerate_multi_hop_paths(
    graph: nx.DiGraph[str],
    max_candidates: int = 1000,
) -> list[tuple[list[str], list[str]]]:
    """Return `(alternating_path, edge_ids)` for directed 2-hop and 3-hop simple paths."""
    two_hop: list[tuple[list[str], list[str]]] = []
    three_hop: list[tuple[list[str], list[str]]] = []

    for u in sorted(graph.nodes):
        for v in sorted(graph.successors(u)):
            if v == u:
                continue
            e1 = graph.edges[u, v]
            for w in sorted(graph.successors(v)):
                if w in {u, v}:
                    continue
                e2 = graph.edges[v, w]
                p2 = [u, str(e1["rel"]), v, str(e2["rel"]), w]
                ids2 = [str(e1["id"]), str(e2["id"])]
                two_hop.append((p2, ids2))
                if len(two_hop) + len(three_hop) >= max_candidates:
                    return two_hop + three_hop
                for x in sorted(graph.successors(w)):
                    if x in {u, v, w}:
                        continue
                    e3 = graph.edges[w, x]
                    p3 = [*p2, str(e3["rel"]), x]
                    ids3 = [*ids2, str(e3["id"])]
                    three_hop.append((p3, ids3))
                    if len(two_hop) + len(three_hop) >= max_candidates:
                        return two_hop + three_hop
    return two_hop + three_hop


def _fallback_verbalize(
    probe_type: ProbeType,
    path: list[str],
    node_by_id: dict[str, ShardNode],
    edge_evidence: list[str],
) -> tuple[str, str, list[str]]:
    node_labels = [node_by_id[nid].label for nid in path[0::2]]
    preds = [p.lower().replace("_", " ") for p in path[1::2]]
    src_lbl = node_labels[0]
    dst_lbl = node_labels[-1]

    if probe_type == ProbeType.REVERSE_DIRECTION:
        question = f"Which upstream mechanism or component {preds[0]} {dst_lbl}, and why?"
        answer = f"{src_lbl} {preds[0]} {dst_lbl}. {' '.join(edge_evidence)}".strip()
        required = [src_lbl]
    elif probe_type == ProbeType.SINGLE_HOP:
        question = f"How does {src_lbl} relate to {dst_lbl}?"
        answer = f"{src_lbl} {preds[0]} {dst_lbl}. {' '.join(edge_evidence)}".strip()
        required = [dst_lbl]
    else:
        question = (
            f"Explain the multi-step architectural relationship connecting {src_lbl} to {dst_lbl}."
        )
        chain_parts = [
            f"{node_labels[i]} {preds[i]} {node_labels[i + 1]}" for i in range(len(preds))
        ]
        answer = f"{'; then '.join(chain_parts)}. {' '.join(edge_evidence)}".strip()
        required = node_labels[1:]

    return question, answer, required


def _verbalize_probe(
    *,
    probe_type: ProbeType,
    path: list[str],
    node_by_id: dict[str, ShardNode],
    edge_evidence: list[str],
    client: ChatClient | None,
    model_id: str | None,
    seed: int,
) -> tuple[str, str, list[str]]:
    fallback_q, fallback_a, fallback_req = _fallback_verbalize(
        probe_type, path, node_by_id, edge_evidence
    )
    if client is None or model_id is None:
        return fallback_q, fallback_a, fallback_req

    direction_note = (
        "Frame the question in REVERSE direction starting from the final concept/effect and asking for the upstream cause/mechanism."
        if probe_type == ProbeType.REVERSE_DIRECTION
        else "Frame a clear technical systems question testing knowledge of this directed path."
    )
    sys_prompt = (
        "You generate technical evaluation probes for a knowledge shard. "
        'Return JSON: {"question": "...", "reference_answer": "...", "required_concepts": ["..."]}.'
    )
    readable_nodes = ", ".join(f"{nid} ({node_by_id[nid].label})" for nid in path[0::2])
    user_prompt = (
        f"Probe type: {probe_type.value}\n"
        f"Path: {', '.join(path)}\n"
        f"Entities: {readable_nodes}\n"
        f"Evidence: {' | '.join(edge_evidence)}\n"
        f"Instruction: {direction_note}"
    )
    try:
        raw = client.generate_json(
            model=model_id,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            seed=seed,
            max_tokens=512,
        )
        q = str(raw.get("question") or "").strip()
        a = str(raw.get("reference_answer") or "").strip()
        req_raw = raw.get("required_concepts")
        req = (
            [str(x).strip() for x in req_raw if str(x).strip()] if isinstance(req_raw, list) else []
        )
        if q and a and req:
            return q, a, req
    except (ValueError, KeyError):
        pass
    return fallback_q, fallback_a, fallback_req


def generate_eval_probes(
    nodes: list[ShardNode],
    edges: list[ShardEdge],
    *,
    config: EvalGenerationConfig,
    client: ChatClient | None = None,
    model_id: str | None = None,
    seed: int = 42,
) -> tuple[list[EvalProbe], dict[str, Any]]:
    """Sample single-hop, multi-hop, and reverse-direction probes for `eval.jsonl`."""
    if not nodes or not edges:
        return [], {"holdout_edge_ids": [], "probe_count": 0}

    rng = random.Random(seed)  # noqa: S311
    node_by_id = {n.id: n for n in nodes}
    edge_by_id = {e.id: e for e in edges}

    graph: nx.DiGraph[str] = nx.DiGraph()
    for node in nodes:
        graph.add_node(node.id, label=node.label)
    for edge in edges:
        if not graph.has_edge(edge.src, edge.dst):
            graph.add_edge(
                edge.src,
                edge.dst,
                id=edge.id,
                rel=edge.rel.value,
                evidence=edge.evidence,
            )

    one_hop_candidates: list[tuple[list[str], list[str]]] = [
        ([e.src, e.rel.value, e.dst], [e.id]) for e in edges
    ]
    multi_hop_candidates = _enumerate_multi_hop_paths(graph)

    rng.shuffle(one_hop_candidates)
    rng.shuffle(multi_hop_candidates)

    target = config.target_probes
    n_multi = min(round(target * config.multi_hop_ratio), len(multi_hop_candidates))
    remaining = max(0, target - n_multi)
    ratio_sum = config.single_hop_ratio + config.reverse_direction_ratio
    single_share = config.single_hop_ratio / ratio_sum if ratio_sum > 0 else 0.5
    n_single = min(round(remaining * single_share), len(one_hop_candidates))
    n_reverse = min(remaining - n_single, len(one_hop_candidates))

    selected_multi = multi_hop_candidates[:n_multi]
    selected_single = one_hop_candidates[:n_single]
    # Pick reverse probes preferring edges not already used in single_hop when enough edges exist
    reverse_pool = one_hop_candidates[n_single:] + one_hop_candidates[:n_single]
    selected_reverse = reverse_pool[:n_reverse]

    scheduled: list[tuple[ProbeType, list[str], list[str]]] = []
    for path, eids in selected_single:
        scheduled.append((ProbeType.SINGLE_HOP, path, eids))
    for path, eids in selected_multi:
        scheduled.append((ProbeType.MULTI_HOP, path, eids))
    for path, eids in selected_reverse:
        scheduled.append((ProbeType.REVERSE_DIRECTION, path, eids))

    probes: list[EvalProbe] = []
    used_edge_ids: set[str] = set()
    for idx, (ptype, path, eids) in enumerate(scheduled, start=1):
        evidences = [edge_by_id[eid].evidence for eid in eids if eid in edge_by_id]
        question, ref_answer, req_concepts = _verbalize_probe(
            probe_type=ptype,
            path=path,
            node_by_id=node_by_id,
            edge_evidence=evidences,
            client=client,
            model_id=model_id,
            seed=seed + idx,
        )
        hops = (len(path) - 1) // 2
        probes.append(
            EvalProbe(
                id=f"eval_{idx:04d}",
                probe_type=ptype,
                hops=hops,
                path=path,
                question=question,
                reference_answer=ref_answer,
                required_concepts=req_concepts,
            )
        )
        used_edge_ids.update(eids)

    holdout_meta = {
        "probe_count": len(probes),
        "holdout_edge_ids": sorted(used_edge_ids),
    }
    return probes, holdout_meta

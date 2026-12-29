"""End-to-end builder assembling a validated `.kshard` from raw BFS extractions."""

from __future__ import annotations

import json
from pathlib import Path

from kshard.config import CanonicalizationConfig, EvalGenerationConfig, PipelineConfig
from kshard.container import write_shard_directory
from kshard.extract.canonicalizer import canonicalize_nodes
from kshard.extract.consensus import build_consensus_graph
from kshard.extract.eval_gen import generate_eval_probes
from kshard.extract.prober import load_raw_extractions
from kshard.llm_client import ChatClient, EmbeddingClient
from kshard.models import ShardBundle, SourceEntry
from kshard.ontology import CORE_SYSTEMS_ONTOLOGY_ID


def build_shard_from_raw(
    raw_dir: Path,
    *,
    shard_id: str,
    out_dir: Path,
    embedder: EmbeddingClient,
    config: PipelineConfig | None = None,
    chat_client: ChatClient | None = None,
    judge_model: str | None = None,
    title: str | None = None,
    domain: str | None = None,
    seed: int = 42,
) -> ShardBundle:
    """Canonicalize raw extractions, filter by cross-model consensus, generate evals, and write `.kshard`."""
    seed_meta, extractions_by_model = load_raw_extractions(raw_dir)
    canon_cfg = config.canonicalization if config is not None else CanonicalizationConfig()
    eval_cfg = config.eval_generation if config is not None else EvalGenerationConfig()

    resolved_judge_model = judge_model
    if resolved_judge_model is None and config is not None and config.source_models:
        resolved_judge_model = config.source_models[0].model_id

    canonical_nodes, raw_to_canonical = canonicalize_nodes(
        extractions_by_model,
        embedder=embedder,
        similarity_threshold=canon_cfg.similarity_threshold,
        llm_judge_low_threshold=canon_cfg.llm_judge_low_threshold,
        enable_llm_judge=canon_cfg.enable_llm_judge,
        judge_client=chat_client,
        judge_model=resolved_judge_model,
    )

    pruned_nodes, consensus_edges = build_consensus_graph(
        extractions_by_model,
        canonical_nodes,
        raw_to_canonical,
        min_consensus_count=canon_cfg.min_consensus_count,
    )
    if not pruned_nodes or not consensus_edges:
        raise ValueError(
            f"Consensus filtering produced an empty shard (min_consensus_count={canon_cfg.min_consensus_count})."
        )

    eval_probes, holdout_meta = generate_eval_probes(
        pruned_nodes,
        consensus_edges,
        config=eval_cfg,
        client=chat_client,
        model_id=resolved_judge_model,
        seed=seed,
    )
    (raw_dir / "holdout_meta.json").write_text(
        json.dumps(holdout_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    raw_sources = seed_meta.get("sources")
    if isinstance(raw_sources, list) and raw_sources:
        sources = [SourceEntry.model_validate(item) for item in raw_sources]
    else:
        sources = [
            SourceEntry(model_id=mid, quantization="Q4_K_M", role="extractor")
            for mid in sorted(extractions_by_model.keys())
        ]

    resolved_title = title or str(seed_meta.get("title") or shard_id)
    resolved_domain = domain or str(seed_meta.get("domain") or "coding-systems")
    resolved_ontology = str(seed_meta.get("ontology") or CORE_SYSTEMS_ONTOLOGY_ID)

    return write_shard_directory(
        out_dir,
        shard_id=shard_id,
        title=resolved_title,
        domain=resolved_domain,
        ontology=resolved_ontology,
        sources=sources,
        nodes=pruned_nodes,
        edges=consensus_edges,
        eval_probes=eval_probes,
        require_no_orphans=True,
    )

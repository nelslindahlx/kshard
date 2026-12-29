"""Stage 1: Resumable multi-model seeded BFS knowledge triple extractor."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError

from kshard.config import PipelineConfig, SeedPackConfig
from kshard.llm_client import ChatClient, OpenAICompatClient
from kshard.models import SourceEntry, StrictModel
from kshard.ontology import (
    NodeType,
    RelationType,
    format_ontology_prompt_guide,
    to_snake_case_id,
)


def normalize_concept_key(label: str) -> str:
    """Normalize a concept label for case-insensitive BFS deduplication."""
    return re.sub(r"\s+", " ", label.strip().lower())


class RawRelationItem(StrictModel):
    """Single directed relationship emitted by a source model during BFS probing."""

    src_label: str = Field(min_length=1)
    src_type: NodeType
    src_summary: str = Field(min_length=1)
    rel: RelationType
    dst_label: str = Field(min_length=1)
    dst_type: NodeType
    dst_summary: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(min_length=1)


class RawConceptExtraction(StrictModel):
    """Validated JSON extraction payload for one probed concept."""

    concept: str = Field(min_length=1)
    concept_type: NodeType
    concept_summary: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    relations: list[RawRelationItem] = Field(min_length=1)


class CheckpointHeader(StrictModel):
    """First-line identity guard in per-model raw extraction checkpoint JSONLs."""

    kind: Literal["meta"] = "meta"
    shard_id: str
    model_id: str
    quantization: str
    role: str
    ontology: str


class CheckpointStep(StrictModel):
    """Per-concept persisted BFS extraction record."""

    kind: Literal["step"] = "step"
    depth: int = Field(ge=0)
    seed_concept: str = Field(min_length=1)
    extraction: RawConceptExtraction


def _build_extraction_system_prompt(min_rels: int, max_rels: int) -> str:
    guide = format_ontology_prompt_guide()
    return (
        "You are a systems engineering knowledge graph extractor. "
        "Return STRICT JSON matching this exact object structure:\n"
        "{\n"
        '  "concept": "<canonical label>",\n'
        '  "concept_type": "<allowed NodeType>",\n'
        '  "concept_summary": "<concise 1-2 sentence technical definition>",\n'
        '  "aliases": ["<optional alias>"],\n'
        '  "relations": [\n'
        "    {\n"
        '      "src_label": "<label>", "src_type": "<NodeType>", "src_summary": "<1 sentence>",\n'
        '      "rel": "<RelationType>",\n'
        '      "dst_label": "<label>", "dst_type": "<NodeType>", "dst_summary": "<1 sentence>",\n'
        '      "confidence": 0.92,\n'
        '      "evidence": "<concise factual technical justification>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        f"Emit between {min_rels} and {max_rels} high-signal technical relationships.\n"
        f"{guide}"
    )


def _probe_single_concept(
    *,
    client: ChatClient,
    model_id: str,
    concept: str,
    min_rels: int,
    max_rels: int,
    max_retries: int,
    seed: int,
) -> RawConceptExtraction | None:
    sys_prompt = _build_extraction_system_prompt(min_rels, max_rels)
    base_user_prompt = (
        f"Concept: {concept}\n"
        "Extract concrete, high-signal systems/coding architectural relationships."
    )
    last_error = ""
    for attempt in range(max_retries + 1):
        user_prompt = (
            base_user_prompt
            if attempt == 0
            else (
                f"{base_user_prompt}\n\n"
                f"REPAIR REQUIRED: Your previous output failed schema validation:\n{last_error}\n"
                "Fix all NodeType and RelationType values and return valid JSON."
            )
        )
        try:
            raw_obj = client.generate_json(
                model=model_id,
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                temperature=0.0,
                seed=seed,
                max_tokens=1400,
            )
            return RawConceptExtraction.model_validate(raw_obj)
        except (ValidationError, ValueError, KeyError) as exc:
            last_error = str(exc)[:500]
    return None


def _load_or_init_checkpoint(
    ckpt_path: Path, expected_header: CheckpointHeader
) -> tuple[set[str], int]:
    """Verify checkpoint header identity and return `(visited_concept_keys, node_count)`."""
    if not ckpt_path.is_file():
        header_line = json.dumps(expected_header.model_dump(mode="json"), separators=(",", ":"))
        ckpt_path.write_text(header_line + "\n", encoding="utf-8")
        return set(), 0

    lines = [ln.strip() for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        header_line = json.dumps(expected_header.model_dump(mode="json"), separators=(",", ":"))
        ckpt_path.write_text(header_line + "\n", encoding="utf-8")
        return set(), 0

    header = CheckpointHeader.model_validate(json.loads(lines[0]))
    if (
        header.shard_id != expected_header.shard_id
        or header.model_id != expected_header.model_id
        or header.ontology != expected_header.ontology
    ):
        raise ValueError(
            f"Checkpoint identity mismatch in {ckpt_path.name}: "
            f"existing=({header.shard_id}, {header.model_id}, {header.ontology}) vs "
            f"requested=({expected_header.shard_id}, {expected_header.model_id}, {expected_header.ontology})"
        )

    visited: set[str] = set()
    discovered_nodes: set[str] = set()
    for raw_line in lines[1:]:
        step = CheckpointStep.model_validate(json.loads(raw_line))
        visited.add(normalize_concept_key(step.seed_concept))
        visited.add(normalize_concept_key(step.extraction.concept))
        discovered_nodes.add(normalize_concept_key(step.extraction.concept))
        for rel in step.extraction.relations:
            discovered_nodes.add(normalize_concept_key(rel.src_label))
            discovered_nodes.add(normalize_concept_key(rel.dst_label))
    return visited, len(discovered_nodes)


def run_seeded_bfs_extraction(
    config: PipelineConfig,
    seed_pack: SeedPackConfig,
    out_dir: Path,
    *,
    client: ChatClient,
    seed: int = 42,
) -> dict[str, Any]:
    """Run seeded BFS extraction independently across all configured source models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_sources: list[SourceEntry] = []
    per_model_stats: dict[str, dict[str, int]] = {}

    for src_cfg in config.source_models:
        active_model_id = src_cfg.model_id
        if isinstance(client, OpenAICompatClient):
            active_model_id = client.resolve_model_id(src_cfg.model_id, src_cfg.fallback_model_id)

        resolved_sources.append(
            SourceEntry(
                model_id=active_model_id,
                quantization=src_cfg.quantization,
                role=src_cfg.role,
            )
        )
        model_slug = to_snake_case_id(active_model_id)
        ckpt_path = out_dir / f"{model_slug}.jsonl"
        header = CheckpointHeader(
            shard_id=seed_pack.shard_id,
            model_id=active_model_id,
            quantization=src_cfg.quantization,
            role=src_cfg.role,
            ontology=config.extraction.ontology,
        )
        visited, approx_nodes = _load_or_init_checkpoint(ckpt_path, header)

        queue: deque[tuple[str, int]] = deque((s, 0) for s in seed_pack.seeds)
        queued_keys: set[str] = {normalize_concept_key(s) for s in seed_pack.seeds}
        steps_written = 0
        skipped_failures = 0

        with ckpt_path.open("a", encoding="utf-8") as fh:
            while queue and approx_nodes < config.extraction.max_nodes_per_model:
                concept, depth = queue.popleft()
                norm_key = normalize_concept_key(concept)
                if norm_key in visited:
                    continue
                visited.add(norm_key)

                extraction = _probe_single_concept(
                    client=client,
                    model_id=active_model_id,
                    concept=concept,
                    min_rels=config.extraction.relations_per_node_min,
                    max_rels=config.extraction.relations_per_node_max,
                    max_retries=config.extraction.max_retries,
                    seed=seed,
                )
                if extraction is None:
                    skipped_failures += 1
                    continue

                step = CheckpointStep(
                    depth=depth,
                    seed_concept=concept,
                    extraction=extraction,
                )
                fh.write(json.dumps(step.model_dump(mode="json"), separators=(",", ":")) + "\n")
                fh.flush()
                steps_written += 1

                new_neighbors: list[str] = []
                for rel in extraction.relations:
                    new_neighbors.append(rel.src_label)
                    new_neighbors.append(rel.dst_label)

                for neighbor in new_neighbors:
                    n_key = normalize_concept_key(neighbor)
                    if n_key not in queued_keys:
                        approx_nodes += 1
                        queued_keys.add(n_key)
                        if (
                            depth + 1 <= config.extraction.max_depth
                            and approx_nodes <= config.extraction.max_nodes_per_model
                        ):
                            queue.append((neighbor, depth + 1))

        per_model_stats[active_model_id] = {
            "steps_written": steps_written,
            "skipped_failures": skipped_failures,
            "visited_concepts": len(visited),
        }

    seed_meta = {
        "shard_id": seed_pack.shard_id,
        "title": seed_pack.title,
        "domain": seed_pack.domain,
        "ontology": config.extraction.ontology,
        "sources": [s.model_dump(mode="json") for s in resolved_sources],
        "stats": per_model_stats,
    }
    (out_dir / "seed_meta.json").write_text(
        json.dumps(seed_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return seed_meta


def load_raw_extractions(
    raw_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[RawConceptExtraction]]]:
    """Load `seed_meta.json` and all per-model `CheckpointStep` JSONLs from `raw_dir`."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw extraction directory not found: {raw_dir}")

    meta_path = raw_dir / "seed_meta.json"
    seed_meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )

    extractions_by_model: dict[str, list[RawConceptExtraction]] = {}
    for jsonl_path in sorted(raw_dir.glob("*.jsonl")):
        lines = [
            ln.strip() for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not lines:
            continue
        header = CheckpointHeader.model_validate(json.loads(lines[0]))
        steps: list[RawConceptExtraction] = []
        for raw_line in lines[1:]:
            step = CheckpointStep.model_validate(json.loads(raw_line))
            steps.append(step.extraction)
        if steps:
            extractions_by_model[header.model_id] = steps

    if not extractions_by_model:
        raise ValueError(f"No valid model extraction JSONLs found in {raw_dir}")
    return seed_meta, extractions_by_model

"""Strict Pydantic v2 data models for `.kshard` v0.1 bundles."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kshard import SPEC_VERSION
from kshard._security import (
    validate_node_id,
    validate_semver,
    validate_sha256_digest,
    validate_shard_id,
)
from kshard.ontology import (
    CORE_SYSTEMS_ONTOLOGY_ID,
    SUPPORTED_ONTOLOGIES,
    NodeType,
    RelationType,
)


class StrictModel(BaseModel):
    """Base Pydantic model forbidding unknown extra fields."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ProbeType(StrEnum):
    """Allowed evaluation probe categories in `eval.jsonl`."""

    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    REVERSE_DIRECTION = "reverse_direction"


class SourceEntry(StrictModel):
    """Model provenance entry inside `manifest.json`."""

    model_id: str = Field(min_length=1)
    quantization: str = Field(min_length=1)
    role: str = Field(min_length=1)


class ShardStats(StrictModel):
    """Entity, relationship, and probe counts recorded in `manifest.json`."""

    nodes: int = Field(ge=0)
    edges: int = Field(ge=0)
    eval_probes: int = Field(ge=0)


class ShardChecksums(StrictModel):
    """SHA-256 payload digests recorded in `manifest.json`."""

    nodes_jsonl: str = Field(alias="nodes.jsonl")
    edges_jsonl: str = Field(alias="edges.jsonl")
    eval_jsonl: str = Field(alias="eval.jsonl")

    @field_validator("nodes_jsonl", "edges_jsonl", "eval_jsonl")
    @classmethod
    def _check_digest(cls, value: str) -> str:
        return validate_sha256_digest(value)


class ShardManifest(StrictModel):
    """Root `manifest.json` specification for a `.kshard` v0.1 bundle."""

    spec_version: str = Field(default=SPEC_VERSION)
    shard_id: str
    version: str = Field(default="1.0.0")
    title: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    ontology: str = Field(default=CORE_SYSTEMS_ONTOLOGY_ID)
    created_at: str
    license: str = Field(default="Apache-2.0", min_length=1)
    sources: list[SourceEntry] = Field(min_length=1)
    stats: ShardStats
    checksums: ShardChecksums

    @field_validator("spec_version")
    @classmethod
    def _check_spec_version(cls, value: str) -> str:
        if value != SPEC_VERSION:
            raise ValueError(f"Unsupported spec_version {value!r}; expected {SPEC_VERSION!r}")
        return value

    @field_validator("shard_id")
    @classmethod
    def _check_shard_id(cls, value: str) -> str:
        return validate_shard_id(value)

    @field_validator("version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        return validate_semver(value)

    @field_validator("ontology")
    @classmethod
    def _check_ontology(cls, value: str) -> str:
        if value not in SUPPORTED_ONTOLOGIES:
            raise ValueError(
                f"Unsupported ontology {value!r}; allowed: {sorted(SUPPORTED_ONTOLOGIES)}"
            )
        return value

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: str) -> str:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp {value!r}") from exc
        return value


class ShardNode(StrictModel):
    """Canonical typed knowledge graph entity in `nodes.jsonl`."""

    id: str
    type: NodeType
    label: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_node_id(value)

    @field_validator("aliases")
    @classmethod
    def _check_aliases(cls, value: list[str]) -> list[str]:
        for alias in value:
            if not alias.strip():
                raise ValueError("Node aliases must not contain empty strings")
        return value


class ShardEdge(StrictModel):
    """Directed typed relationship in `edges.jsonl`."""

    id: str = Field(min_length=1)
    src: str
    rel: RelationType
    dst: str
    confidence: float = Field(ge=0.0, le=1.0)
    consensus_count: int = Field(ge=1)
    sources: list[str] = Field(min_length=1)
    evidence: str = Field(min_length=1)

    @field_validator("src", "dst")
    @classmethod
    def _check_endpoints(cls, value: str) -> str:
        return validate_node_id(value)

    @field_validator("sources")
    @classmethod
    def _check_sources(cls, value: list[str]) -> list[str]:
        for src_model in value:
            if not src_model.strip():
                raise ValueError("Edge sources must not contain empty strings")
        return value

    @model_validator(mode="after")
    def _reject_self_loop(self) -> ShardEdge:
        if self.src == self.dst:
            raise ValueError(f"Self-loop edges are prohibited: src == dst == {self.src!r}")
        return self


class EvalProbe(StrictModel):
    """Bundled retention probe in `eval.jsonl`."""

    id: str = Field(min_length=1)
    probe_type: ProbeType
    hops: int = Field(ge=1)
    path: list[str] = Field(min_length=3)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    required_concepts: list[str] = Field(min_length=1)

    @field_validator("required_concepts")
    @classmethod
    def _check_required_concepts(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("required_concepts must not contain empty strings")
        return value

    @model_validator(mode="after")
    def _validate_path_structure(self) -> EvalProbe:
        expected_len = 2 * self.hops + 1
        if len(self.path) != expected_len:
            raise ValueError(
                f"EvalProbe path length ({len(self.path)}) must equal 2 * hops + 1 ({expected_len})"
            )
        if self.probe_type == ProbeType.SINGLE_HOP and self.hops != 1:
            raise ValueError("single_hop probes must have hops == 1")
        if self.probe_type == ProbeType.MULTI_HOP and self.hops < 2:
            raise ValueError("multi_hop probes must have hops >= 2")

        allowed_rels = {r.value for r in RelationType}
        for idx, token in enumerate(self.path):
            if idx % 2 == 0:
                validate_node_id(token)
            elif token not in allowed_rels:
                raise ValueError(
                    f"Invalid predicate {token!r} at path index {idx}; must be in {CORE_SYSTEMS_ONTOLOGY_ID}"
                )
        return self


class ShardBundle(StrictModel):
    """In-memory validated representation of a complete `.kshard` bundle."""

    manifest: ShardManifest
    nodes: list[ShardNode]
    edges: list[ShardEdge]
    eval_probes: list[EvalProbe]

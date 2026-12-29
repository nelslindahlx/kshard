"""Strict Pydantic v2 configuration loaders for pipeline YAML and seed packs."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field, field_validator, model_validator

from kshard._security import validate_shard_id
from kshard.models import StrictModel
from kshard.ontology import CORE_SYSTEMS_ONTOLOGY_ID, SUPPORTED_ONTOLOGIES


class LLMConfig(StrictModel):
    """Local OpenAI-compatible / Ollama endpoint configuration."""

    provider: str = Field(default="ollama", min_length=1)
    base_url: str = Field(default="http://localhost:11434/v1", min_length=1)
    api_key: str = Field(default="ollama")
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    allow_remote: bool = Field(default=False)


class SourceModelConfig(StrictModel):
    """Source model definition for multi-model knowledge extraction."""

    model_id: str = Field(min_length=1)
    fallback_model_id: str | None = Field(default=None)
    quantization: str = Field(default="Q4_K_M", min_length=1)
    role: str = Field(default="extractor", min_length=1)


class TargetModelConfig(StrictModel):
    """Destination 3B target model identifiers across backends."""

    hf_model_id: str = Field(default="Qwen/Qwen2.5-3B-Instruct", min_length=1)
    mlx_model_id: str = Field(default="mlx-community/Qwen2.5-3B-Instruct-4bit", min_length=1)
    ollama_model_id: str = Field(default="qwen2.5:3b-instruct", min_length=1)


class EmbeddingsConfig(StrictModel):
    """Embedding backend configuration."""

    provider: str = Field(default="ollama", min_length=1)
    ollama_model_id: str = Field(default="nomic-embed-text", min_length=1)
    hf_fallback_model_id: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)


class ExtractionConfig(StrictModel):
    """Seeded BFS extraction parameters."""

    ontology: str = Field(default=CORE_SYSTEMS_ONTOLOGY_ID)
    max_depth: int = Field(default=2, ge=1, le=5)
    max_nodes_per_model: int = Field(default=500, ge=2)
    relations_per_node_min: int = Field(default=5, ge=1)
    relations_per_node_max: int = Field(default=10, ge=1)
    max_retries: int = Field(default=1, ge=0, le=5)

    @field_validator("ontology")
    @classmethod
    def _check_ontology(cls, value: str) -> str:
        if value not in SUPPORTED_ONTOLOGIES:
            raise ValueError(f"Unsupported ontology {value!r}")
        return value

    @model_validator(mode="after")
    def _check_relation_bounds(self) -> ExtractionConfig:
        if self.relations_per_node_max < self.relations_per_node_min:
            raise ValueError("relations_per_node_max must be >= relations_per_node_min")
        return self


class CanonicalizationConfig(StrictModel):
    """Embedding deduplication and cross-model consensus thresholds."""

    similarity_threshold: float = Field(default=0.88, ge=0.0, le=1.0)
    llm_judge_low_threshold: float = Field(default=0.82, ge=0.0, le=1.0)
    enable_llm_judge: bool = Field(default=True)
    min_consensus_count: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _check_thresholds(self) -> CanonicalizationConfig:
        if self.llm_judge_low_threshold > self.similarity_threshold:
            raise ValueError("llm_judge_low_threshold must be <= similarity_threshold")
        return self


class EvalGenerationConfig(StrictModel):
    """Bundled evaluation probe sampling ratios."""

    target_probes: int = Field(default=90, ge=1)
    single_hop_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    multi_hop_ratio: float = Field(default=0.40, ge=0.0, le=1.0)
    reverse_direction_ratio: float = Field(default=0.30, ge=0.0, le=1.0)


class GraphRAGConfig(StrictModel):
    """Mode A 2-hop GraphRAG retrieval settings."""

    top_k: int = Field(default=5, ge=1)
    hops: int = Field(default=2, ge=1, le=4)
    max_context_tokens: int = Field(default=1500, ge=128)


class LoRAConfig(StrictModel):
    """Mode B LoRA compilation and verbalization hyperparameters."""

    backend: str = Field(default="auto")
    load_in_4bit: bool = Field(default=False)
    gradient_checkpointing: bool = Field(default=True)
    max_seq_length: int = Field(default=1024, ge=128)
    rank: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    learning_rate: float = Field(default=1.0e-4, gt=0.0)
    lr_scheduler: str = Field(default="cosine")
    epochs: int = Field(default=3, ge=1)
    max_train_samples: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    min_edge_walk_coverage: int = Field(default=3, ge=1)
    walk_min_length: int = Field(default=2, ge=1)
    walk_max_length: int = Field(default=4, ge=1)
    replay_mix_ratio: float = Field(default=0.20, ge=0.0, le=0.80)


class PipelineConfig(StrictModel):
    """Complete `kshard` YAML configuration."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    source_models: list[SourceModelConfig] = Field(min_length=1)
    target_model: TargetModelConfig = Field(default_factory=TargetModelConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    canonicalization: CanonicalizationConfig = Field(default_factory=CanonicalizationConfig)
    eval_generation: EvalGenerationConfig = Field(default_factory=EvalGenerationConfig)
    graphrag: GraphRAGConfig = Field(default_factory=GraphRAGConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)


class SeedPackConfig(StrictModel):
    """Seed concept specification for extracting a domain `.kshard`."""

    shard_id: str
    title: str = Field(min_length=1)
    domain: str = Field(default="coding-systems", min_length=1)
    ontology: str = Field(default=CORE_SYSTEMS_ONTOLOGY_ID)
    seeds: list[str] = Field(min_length=1)

    @field_validator("shard_id")
    @classmethod
    def _check_shard_id(cls, value: str) -> str:
        return validate_shard_id(value)

    @field_validator("ontology")
    @classmethod
    def _check_ontology(cls, value: str) -> str:
        if value not in SUPPORTED_ONTOLOGIES:
            raise ValueError(f"Unsupported ontology {value!r}")
        return value

    @field_validator("seeds")
    @classmethod
    def _check_seeds(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip() for s in value if s.strip()]
        if not cleaned:
            raise ValueError("SeedPackConfig must include at least one non-empty seed")
        return cleaned


def load_pipeline_config(path: Path) -> PipelineConfig:
    """Load and validate a `PipelineConfig` from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Pipeline config {path} must be a YAML mapping")
    return PipelineConfig.model_validate(raw)


def load_seed_pack(path: Path) -> SeedPackConfig:
    """Load and validate a `SeedPackConfig` from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Seed pack {path} must be a YAML mapping")
    return SeedPackConfig.model_validate(raw)

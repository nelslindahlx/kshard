"""Milestone 2 tests for canonicalization, consensus, HTTP LLM clients, and end-to-end build."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx
import yaml
from typer.testing import CliRunner

from kshard.cli import app
from kshard.config import load_pipeline_config, load_seed_pack
from kshard.container import inspect_shard, validate_shard
from kshard.extract.canonicalizer import canonicalize_nodes
from kshard.extract.consensus import build_consensus_graph
from kshard.extract.prober import (
    RawConceptExtraction,
    RawRelationItem,
    run_seeded_bfs_extraction,
)
from kshard.llm_client import (
    HashingEmbeddingClient,
    MockLLMClient,
    OllamaEmbeddingClient,
    OpenAICompatClient,
    extract_json_object,
)
from kshard.ontology import NodeType, RelationType

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ControlledEmbedder:
    """Embedder placing two variants in the `[0.82, 0.88)` ambiguous judge band."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        # Cosine similarity between [1.0, 0.0, 0.0] and [0.85, sqrt(1-0.85^2), 0.0] is 0.85
        rows: list[list[float]] = []
        for txt in texts:
            low = txt.lower()
            if "ebpf verifier:" in low:
                rows.append([1.0, 0.0, 0.0])
            elif "linux bpf static checker:" in low:
                rows.append([0.85, float(np.sqrt(1.0 - 0.85**2)), 0.0])
            else:
                rows.append([0.0, 0.0, 1.0])
        return np.asarray(rows, dtype=np.float32)


def test_canonicalizer_embedding_and_llm_judge_dedup_plus_consensus() -> None:
    ext_a = RawConceptExtraction(
        concept="eBPF Verifier",
        concept_type=NodeType.MECHANISM,
        concept_summary="In-kernel static analyzer checking memory safety and loop bounds.",
        aliases=["BPF Verifier"],
        relations=[
            RawRelationItem(
                src_label="eBPF Verifier",
                src_type=NodeType.MECHANISM,
                src_summary="In-kernel static analyzer checking memory safety and loop bounds.",
                rel=RelationType.PREVENTS,
                dst_label="Unbounded Loop",
                dst_type=NodeType.ERROR_MODE,
                dst_summary="Infinite loop hanging the kernel.",
                confidence=0.95,
                evidence="Verifier rejects unbounded loops.",
            ),
            RawRelationItem(
                src_label="eBPF Verifier",
                src_type=NodeType.MECHANISM,
                src_summary="In-kernel static analyzer.",
                rel=RelationType.USES,
                dst_label="Model A Noise",
                dst_type=NodeType.CONCEPT,
                dst_summary="Uncorroborated node only mentioned by Model A.",
                confidence=0.60,
                evidence="Noise.",
            ),
        ],
    )
    ext_b = RawConceptExtraction(
        concept="Linux BPF Static Checker",
        concept_type=NodeType.MECHANISM,
        concept_summary="Kernel BPF verifier checking termination and helper calls.",
        aliases=[],
        relations=[
            RawRelationItem(
                src_label="Linux BPF Static Checker",
                src_type=NodeType.MECHANISM,
                src_summary="Kernel BPF verifier checking termination and helper calls.",
                rel=RelationType.PREVENTS,
                dst_label="Unbounded Loop",
                dst_type=NodeType.ERROR_MODE,
                dst_summary="Non-terminating loop in BPF bytecode.",
                confidence=0.93,
                evidence="BPF static checker prevents unbounded loops via DAG verification.",
            )
        ],
    )

    extractions = {"model_a": [ext_a], "model_b": [ext_b]}
    nodes, mapping = canonicalize_nodes(
        extractions,
        embedder=_ControlledEmbedder(),
        similarity_threshold=0.88,
        llm_judge_low_threshold=0.82,
        enable_llm_judge=True,
        judge_client=MockLLMClient(),
        judge_model="model_a",
    )

    pruned_nodes, edges = build_consensus_graph(
        extractions,
        nodes,
        mapping,
        min_consensus_count=2,
    )
    # "Model A Noise" edge had consensus_count=1 -> filtered out, and its orphan node pruned!
    assert len(edges) == 1
    assert edges[0].consensus_count == 2
    assert edges[0].rel == RelationType.PREVENTS
    assert len(pruned_nodes) == 2
    node_ids = {n.id for n in pruned_nodes}
    assert "model_a_noise" not in node_ids


def test_three_seed_smoke_extract_and_build_cli_acceptance(tmp_path: Path) -> None:
    """Milestone 2 acceptance: 3-seed extract + build produces valid .kshard with 0 orphans."""
    cfg_data = yaml.safe_load((REPO_ROOT / "configs" / "mvp_local.yaml").read_text("utf-8"))
    cfg_data["extraction"]["max_depth"] = 1
    cfg_data["extraction"]["max_nodes_per_model"] = 25
    cfg_data["extraction"]["relations_per_node_min"] = 3
    cfg_data["extraction"]["relations_per_node_max"] = 5
    cfg_data["eval_generation"]["target_probes"] = 10
    cfg_path = tmp_path / "smoke_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    seed_path = tmp_path / "three_seeds.yaml"
    seed_path.write_text(
        yaml.safe_dump(
            {
                "shard_id": "systems.rust-smoke",
                "title": "Rust Async Smoke Test",
                "domain": "coding-systems",
                "ontology": "core-systems-v1",
                "seeds": ["Future Trait", "Waker", "Tokio Runtime"],
            }
        ),
        encoding="utf-8",
    )

    raw_dir = tmp_path / "raw_rust"
    shard_dir = tmp_path / "systems.rust-smoke.kshard"

    runner = CliRunner()
    ext_res = runner.invoke(
        app,
        [
            "extract",
            "--config",
            str(cfg_path),
            "--seeds",
            str(seed_path),
            "--out",
            str(raw_dir),
            "--mock",
        ],
    )
    assert ext_res.exit_code == 0, ext_res.output

    # Verify resumable extraction skips already-visited seeds cleanly and rejects mismatched shard_id
    resume_res = runner.invoke(
        app,
        [
            "extract",
            "--config",
            str(cfg_path),
            "--seeds",
            str(seed_path),
            "--out",
            str(raw_dir),
            "--mock",
        ],
    )
    assert resume_res.exit_code == 0

    mismatch_seeds = tmp_path / "other_seeds.yaml"
    mismatch_seeds.write_text(
        yaml.safe_dump(
            {
                "shard_id": "systems.other-shard",
                "title": "Other",
                "seeds": ["eBPF"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        run_seeded_bfs_extraction(
            load_pipeline_config(cfg_path),
            load_seed_pack(mismatch_seeds),
            raw_dir,
            client=MockLLMClient(),
        )

    build_res = runner.invoke(
        app,
        [
            "build",
            "--raw",
            str(raw_dir),
            "--shard-id",
            "systems.rust-smoke",
            "--out",
            str(shard_dir),
            "--config",
            str(cfg_path),
            "--mock",
        ],
    )
    assert build_res.exit_code == 0, build_res.output

    bundle = validate_shard(shard_dir, require_no_orphans=True)
    assert len(bundle.nodes) >= 6
    assert len(bundle.edges) >= 6
    assert len(bundle.eval_probes) == 10
    assert (raw_dir / "holdout_meta.json").is_file()

    summary = inspect_shard(shard_dir)
    assert summary["graph_health"]["orphan_node_count"] == 0
    assert set(summary["probe_types"].keys()) == {
        "single_hop",
        "multi_hop",
        "reverse_direction",
    }


def test_repair_retry_and_http_clients_with_respx() -> None:
    assert extract_json_object('```json\n{"ok": true}\n```') == {"ok": True}

    emb = HashingEmbeddingClient(dim=64).embed_texts(["eBPF Verifier", "eBPF Verifier"])
    assert emb.shape == (2, 64)
    assert float(emb[0] @ emb[1]) == pytest.approx(1.0, abs=1e-5)

    # Test OpenAICompatClient & OllamaEmbeddingClient over mocked HTTP
    with respx.mock(base_url="http://localhost:11434/v1") as router:
        router.get("/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "llama3:8b"}]})
        )
        router.post("/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"answer": "verified"}'}}]},
            )
        )
        router.post("/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 3.0]},
                        {"index": 0, "embedding": [4.0, 0.0]},
                    ]
                },
            )
        )

        client = OpenAICompatClient("http://localhost:11434/v1")
        try:
            assert client.resolve_model_id("missing:14b", "llama3:8b") == "llama3:8b"
            assert client.generate_json(
                model="llama3:8b", system_prompt="sys", user_prompt="usr"
            ) == {"answer": "verified"}
            assert (
                client.generate_text(model="llama3:8b", system_prompt="sys", user_prompt="usr")
                == '{"answer": "verified"}'
            )
        finally:
            client.close()

        ollama_emb = OllamaEmbeddingClient("nomic-embed-text", base_url="http://localhost:11434/v1")
        vecs = ollama_emb.embed_texts(["first", "second"])
        assert vecs.shape == (2, 2)
        assert float(vecs[0, 0]) == pytest.approx(1.0)
        assert float(vecs[1, 1]) == pytest.approx(1.0)


def test_prober_retries_once_on_invalid_json_schema(tmp_path: Path) -> None:
    class _FlakyClient(MockLLMClient):
        def __init__(self) -> None:
            self.calls = 0

        def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return {"concept": "Broken", "concept_type": "InvalidNodeType"}
            if self.calls == 2:
                assert "REPAIR REQUIRED" in str(kwargs.get("user_prompt"))
            return super().generate_json(**kwargs)

    cfg = load_pipeline_config(REPO_ROOT / "configs" / "mvp_local_8gb.yaml")
    cfg.source_models = cfg.source_models[:1]
    cfg.extraction.max_depth = 1
    cfg.extraction.max_nodes_per_model = 5

    seeds = load_seed_pack(REPO_ROOT / "configs" / "seeds" / "rust_async.yaml")
    seeds.seeds = ["Waker"]

    flaky = _FlakyClient()
    meta = run_seeded_bfs_extraction(cfg, seeds, tmp_path / "raw_retry", client=flaky)
    first_stats = next(iter(meta["stats"].values()))
    assert first_stats["steps_written"] >= 1
    assert flaky.calls >= 2

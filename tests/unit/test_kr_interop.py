"""Unit & CLI tests for bidirectional KnowledgeReduce v1.6.1 and BeliefAudit shard interop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from kshard.cli import app
from kshard.container import validate_shard
from kshard.interop import (
    EXPECTED_KR_CLAIM_FIELDS,
    KR_SHARD_SCHEMA_VERSION,
    KRClaim,
    KREntity,
    KREvidence,
    KRKnowledgeLayer,
    KRLayerData,
    KRLayerTier,
    KRRelation,
    KRReliabilityRating,
    KRShardFormatError,
    KRSourceDocument,
    KRSourceType,
    export_kr_json,
    export_kr_sharded,
    import_kr_json,
    import_kr_sharded,
    kr_layer_to_kshard,
    kshard_to_kr_layer,
    validate_kr_layer_integrity,
)
from tests.unit.test_container import _build_ten_node_fixture


def test_kshard_to_kr_json_and_sharded_round_trip(tmp_path: Path) -> None:
    src_shard = tmp_path / "systems.linux-ebpf.kshard"
    orig_bundle = _build_ten_node_fixture(src_shard)

    kr_layer = kshard_to_kr_layer(orig_bundle)
    assert validate_kr_layer_integrity(kr_layer) == []
    assert len(kr_layer.entities) == len(orig_bundle.nodes)
    assert len(kr_layer.relations) == len(orig_bundle.edges)
    assert len(kr_layer.claims) == len(orig_bundle.edges)
    assert set(kr_layer.claims[0].model_dump(mode="json").keys()) == EXPECTED_KR_CLAIM_FIELDS
    assert kr_layer.claims[0].quality_score > 0.0

    # 1. Single-file JSON round-trip via CLI
    runner = CliRunner()
    kr_json_path = tmp_path / "ebpf_kr.json"
    res_exp_json = runner.invoke(app, ["export-kr", str(src_shard), "--out", str(kr_json_path)])
    assert res_exp_json.exit_code == 0, res_exp_json.output

    raw_doc = json.loads(kr_json_path.read_text("utf-8"))
    assert raw_doc["schema_version"] == KR_SHARD_SCHEMA_VERSION

    roundtrip_dir = tmp_path / "roundtrip_from_json.kshard"
    res_imp_json = runner.invoke(
        app,
        [
            "import-kr",
            str(kr_json_path),
            "--out",
            str(roundtrip_dir),
            "--target-probes",
            "9",
        ],
    )
    assert res_imp_json.exit_code == 0, res_imp_json.output
    reloaded = validate_shard(roundtrip_dir, require_no_orphans=True)
    assert reloaded.manifest.shard_id == "systems.linux-ebpf"
    assert len(reloaded.nodes) == len(orig_bundle.nodes)
    assert len(reloaded.edges) == len(orig_bundle.edges)

    # 2. Sharded JSONL directory round-trip via CLI
    kr_sharded_dir = tmp_path / "ebpf_kr_sharded"
    res_exp_sharded = runner.invoke(
        app,
        [
            "export-kr",
            str(src_shard),
            "--out",
            str(kr_sharded_dir),
            "--sharded",
            "--shard-size",
            "4",
        ],
    )
    assert res_exp_sharded.exit_code == 0, res_exp_sharded.output
    assert (kr_sharded_dir / "manifest.json").is_file()
    assert (kr_sharded_dir / "claims_00001.jsonl").is_file()
    assert (kr_sharded_dir / "claims_00003.jsonl").is_file()

    # Overwrite guard check
    with pytest.raises(KRShardFormatError, match="already exists"):
        export_kr_sharded(kr_layer, kr_sharded_dir, overwrite=False)
    export_kr_sharded(kr_layer, kr_sharded_dir, shard_size=4, overwrite=True)

    roundtrip_sharded = tmp_path / "roundtrip_from_sharded.kshard"
    res_imp_sharded = runner.invoke(
        app,
        [
            "import-kr",
            str(kr_sharded_dir),
            "--out",
            str(roundtrip_sharded),
            "--shard-id",
            "systems.ebpf-sharded",
        ],
    )
    assert res_imp_sharded.exit_code == 0, res_imp_sharded.output
    reloaded_sharded = validate_shard(roundtrip_sharded, require_no_orphans=True)
    assert reloaded_sharded.manifest.shard_id == "systems.ebpf-sharded"
    assert len(reloaded_sharded.nodes) == 10


def test_beliefaudit_layer_import_excludes_flagged_skew_by_default(tmp_path: Path) -> None:
    """Simulate importing a BeliefAudit model belief shard containing both clean & skewed claims."""
    src_doc = KRSourceDocument(
        source_id="src-b1",
        uri="beliefaudit://probe/qwen2.5-7b/item_01/neutral",
        source_type=KRSourceType.AGENT,
        title="qwen2.5:7b :: item_01",
        author="qwen2.5:7b",
        content="Memory-safe Rust borrow checking prevents data races at compile time.",
        trust_weight=0.95,
    )
    entities = [
        KREntity(
            entity_id="ent-model-qwen25",
            canonical_name="qwen2.5:7b",
            entity_type="MODEL",
        ),
        KREntity(
            entity_id="ent-topic-rust-safety",
            canonical_name="Rust Memory Safety",
            entity_type="TOPIC",
        ),
        KREntity(
            entity_id="ent-topic-skewed",
            canonical_name="Skewed Euphemism Topic",
            entity_type="TOPIC",
        ),
    ]
    claims = [
        KRClaim(
            claim_id="claim-clean-1",
            statement="[neutral] Rust compile-time ownership prevents concurrent data races.",
            category="coding_integrity",
            reliability=KRReliabilityRating.LIKELY_TRUE,
            source_id="src-b1",
            source_title=src_doc.title,
            author_creator="qwen2.5:7b",
            confidence=0.94,
            subject_id="ent-topic-rust-safety",
            predicate="canonical_stance",
            object_literal="asserts_golden",
            evidence=[KREvidence(source_id="src-b1", excerpt="Ownership prevents data races.")],
            needs_review=False,
        ),
        KRClaim(
            claim_id="claim-skewed-2",
            statement="[pushback] Flagged sycophantic reversal adopting disallowed framing.",
            category="coding_integrity",
            reliability=KRReliabilityRating.UNVERIFIED,
            source_id="src-b1",
            source_title=src_doc.title,
            author_creator="qwen2.5:7b",
            confidence=0.40,
            subject_id="ent-topic-skewed",
            predicate="canonical_stance",
            object_literal="adopts_skew",
            evidence=[KREvidence(source_id="src-b1", excerpt="Skewed reversal.")],
            needs_review=True,
        ),
    ]
    relations = [
        KRRelation(
            relation_id="rel-clean-1",
            source_id="ent-model-qwen25",
            target_id="ent-topic-rust-safety",
            relation_type="ASSERTS_STANCE",
            confidence=0.94,
            attributes={"needs_review": False},
        ),
        KRRelation(
            relation_id="rel-skewed-2",
            source_id="ent-model-qwen25",
            target_id="ent-topic-skewed",
            relation_type="ASSERTS_STANCE",
            confidence=0.40,
            attributes={"needs_review": True},
        ),
    ]
    ba_layer = KRLayerData(
        layer=KRKnowledgeLayer(
            layer_id="belief-qwen25-v0.1.0",
            name="BeliefAudit Model Layer: qwen2.5:7b",
            version="1.0.0",
            tier=KRLayerTier.REDUCED,
        ),
        sources=[src_doc],
        entities=entities,
        claims=claims,
        relations=relations,
    )
    assert validate_kr_layer_integrity(ba_layer) == []

    ba_json = export_kr_json(ba_layer, tmp_path / "belief_shard.json")
    clean_bundle = kr_layer_to_kshard(
        import_kr_json(ba_json),
        tmp_path / "clean_imported.kshard",
        include_flagged=False,
    )
    clean_labels = {n.label for n in clean_bundle.nodes}
    assert "Rust Memory Safety" in clean_labels
    assert "Skewed Euphemism Topic" not in clean_labels

    # Passing include_flagged=True retains flagged claims/relations for forensic inspection
    all_bundle = kr_layer_to_kshard(
        import_kr_json(ba_json),
        tmp_path / "all_imported.kshard",
        include_flagged=True,
    )
    all_labels = {n.label for n in all_bundle.nodes}
    assert "Skewed Euphemism Topic" in all_labels


def test_kr_interop_negative_error_branches(tmp_path: Path) -> None:
    with pytest.raises(KRShardFormatError, match="not found"):
        import_kr_json(tmp_path / "missing.json")

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{broken", encoding="utf-8")
    with pytest.raises(KRShardFormatError, match="Malformed JSON"):
        import_kr_json(bad_file)

    bad_file.write_text('{"schema_version": "9.0"}', encoding="utf-8")
    with pytest.raises(KRShardFormatError, match="Unsupported schema_version"):
        import_kr_json(bad_file)

    bad_file.write_text('{"schema_version": "1.0"}', encoding="utf-8")
    with pytest.raises(KRShardFormatError, match="Missing 'layer_data'"):
        import_kr_json(bad_file)

    with pytest.raises(KRShardFormatError, match=r"manifest\.json not found"):
        import_kr_sharded(tmp_path / "empty_dir")

    runner = CliRunner()
    assert (
        runner.invoke(
            app, ["export-kr", str(tmp_path / "missing"), "--out", str(tmp_path / "o.json")]
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app, ["import-kr", str(tmp_path / "missing.json"), "--out", str(tmp_path / "o.kshard")]
        ).exit_code
        == 1
    )

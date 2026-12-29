"""Golden seed & configuration contract tests."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_mvp_configs_and_seed_packs_match_spec_contract() -> None:
    mvp_cfg = yaml.safe_load((REPO_ROOT / "configs" / "mvp_local.yaml").read_text(encoding="utf-8"))
    assert isinstance(mvp_cfg, dict)
    assert mvp_cfg["extraction"]["ontology"] == "core-systems-v1"
    assert mvp_cfg["canonicalization"]["min_consensus_count"] == 2
    assert mvp_cfg["lora"]["rank"] == 16
    assert mvp_cfg["lora"]["alpha"] == 32

    for seed_file, expected_id in (
        ("rust_async.yaml", "systems.rust-async"),
        ("linux_ebpf.yaml", "systems.linux-ebpf"),
    ):
        payload = yaml.safe_load(
            (REPO_ROOT / "configs" / "seeds" / seed_file).read_text(encoding="utf-8")
        )
        assert isinstance(payload, dict)
        assert payload["shard_id"] == expected_id
        assert payload["ontology"] == "core-systems-v1"
        seeds = payload["seeds"]
        assert isinstance(seeds, list)
        assert len(seeds) == 20
        assert len(set(seeds)) == 20

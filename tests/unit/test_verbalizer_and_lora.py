"""Milestone 4 tests for 4-format random-walk verbalization, anti-leakage, replay mix, and LoRA compilers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from kshard.cli import app
from kshard.config import LoRAConfig
from kshard.pickup.lora_peft import (
    detect_lora_backend,
    linear_merge_tensors,
    ties_merge_tensors,
)
from kshard.pickup.verbalizer import (
    ChatMessage,
    ChatTrainingExample,
    VerbalizationFormat,
    compile_sft_corpus,
    verify_no_eval_leakage,
)
from tests.unit.test_container import _build_ten_node_fixture


def test_verbalizer_edge_coverage_replay_ratio_and_anti_leakage_gate(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    bundle = _build_ten_node_fixture(shard_dir)

    corpus_dir = tmp_path / "corpus"
    manifest = compile_sft_corpus(
        [bundle],
        corpus_dir,
        lora_config=LoRAConfig(min_edge_walk_coverage=3, replay_mix_ratio=0.20),
    )
    assert manifest.anti_leakage_verified is True
    assert manifest.min_observed_edge_coverage >= 3
    total_pre_split = manifest.shard_examples + manifest.replay_examples
    observed_replay_share = manifest.replay_examples / total_pre_split
    assert observed_replay_share == pytest.approx(0.20, abs=0.05)

    train_lines = (corpus_dir / "train.jsonl").read_text("utf-8").splitlines()
    valid_lines = (corpus_dir / "valid.jsonl").read_text("utf-8").splitlines()
    assert len(train_lines) == manifest.train_examples
    assert len(valid_lines) == manifest.valid_examples
    first_row = json.loads(train_lines[0])
    assert len(first_row["messages"]) == 3

    # Verify mechanical anti-leakage gate blocks leaked eval question or reference answer
    leaked_q = ChatTrainingExample(
        messages=[
            ChatMessage(role="user", content=bundle.eval_probes[0].question),
            ChatMessage(role="assistant", content="Unrelated response."),
        ],
        format_type=VerbalizationFormat.FORWARD_QA,
        shard_id=bundle.manifest.shard_id,
    )
    with pytest.raises(ValueError, match="exact eval question match"):
        verify_no_eval_leakage([leaked_q], bundle.eval_probes)

    leaked_a = ChatTrainingExample(
        messages=[
            ChatMessage(role="user", content="Custom question"),
            ChatMessage(role="assistant", content=bundle.eval_probes[0].reference_answer),
        ],
        format_type=VerbalizationFormat.FORWARD_QA,
        shard_id=bundle.manifest.shard_id,
    )
    with pytest.raises(ValueError, match="exact eval reference_answer match"):
        verify_no_eval_leakage([leaked_a], bundle.eval_probes)


def test_compile_lora_cli_multi_shard_peft_and_mlx_dry_run_plus_ties_merge(tmp_path: Path) -> None:
    shard_1 = tmp_path / "s1.kshard"
    shard_2 = tmp_path / "s2.kshard"
    _build_ten_node_fixture(shard_1)
    _build_ten_node_fixture(shard_2)

    runner = CliRunner()
    peft_out = tmp_path / "adapter_peft"
    res_peft = runner.invoke(
        app,
        [
            "compile-lora",
            "--shards",
            str(shard_1),
            "--shards",
            str(shard_2),
            "--base-model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--out",
            str(peft_out),
            "--backend",
            "peft",
            "--load-in-4bit",
            "--epochs",
            "1",
            "--dry-run",
        ],
    )
    assert res_peft.exit_code == 0, res_peft.output
    peft_manifest = json.loads((peft_out / "adapter_manifest.json").read_text("utf-8"))
    assert peft_manifest["backend"] == "peft"
    assert peft_manifest["lora"]["load_in_4bit"] is True
    assert (peft_out / "peft_train_spec.json").is_file()

    mlx_out = tmp_path / "adapter_mlx"
    res_mlx = runner.invoke(
        app,
        [
            "compile-lora",
            "--shards",
            str(shard_1),
            "--base-model",
            "mlx-community/Qwen2.5-3B-Instruct-4bit",
            "--out",
            str(mlx_out),
            "--backend",
            "mlx",
            "--dry-run",
        ],
    )
    assert res_mlx.exit_code == 0, res_mlx.output
    assert (mlx_out / "mlx_lora_config.yaml").is_file()

    assert detect_lora_backend("peft") == "peft"
    assert detect_lora_backend("mlx") == "mlx"
    assert detect_lora_backend("auto") in {"mlx", "peft"}
    with pytest.raises(ValueError, match="Unsupported LoRA backend"):
        detect_lora_backend("invalid")

    # Verify linear and TIES multi-adapter delta merging
    t1 = np.asarray([[2.0, -0.01], [0.02, -4.0]], dtype=np.float32)
    t2 = np.asarray([[4.0, 0.01], [-0.01, -2.0]], dtype=np.float32)
    lin = linear_merge_tensors([t1, t2], weights=[0.5, 0.5])
    assert float(lin[0, 0]) == pytest.approx(3.0)
    assert float(lin[1, 1]) == pytest.approx(-3.0)

    ties = ties_merge_tensors([t1, t2], density=0.5)
    assert float(ties[0, 0]) == pytest.approx(3.0)
    assert float(ties[0, 1]) == pytest.approx(0.0)
    assert float(ties[1, 1]) == pytest.approx(-3.0)

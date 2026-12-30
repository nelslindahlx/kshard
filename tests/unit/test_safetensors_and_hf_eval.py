"""Unit tests for pure-NumPy `.safetensors` IO, disk TIES/linear merging, and `SubprocessHFEngine`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import kshard.eval.hf_local as hf_local_mod
from kshard.cli import app
from kshard.eval.hf_local import HFEngineResponder, SubprocessHFEngine
from kshard.llm_client import HashingEmbeddingClient
from kshard.pickup.graphrag import GraphRAGIndex
from kshard.pickup.lora_peft import merge_peft_adapters_on_disk
from kshard.pickup.safetensors_io import (
    load_safetensors_float32,
    save_safetensors_from_float32,
)
from tests.unit.test_container import _build_ten_node_fixture

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fake_peft_adapter(
    root_dir: Path,
    *,
    scale: float,
    rank: int = 16,
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
) -> Path:
    ad_dir = root_dir / "adapter"
    ad_dir.mkdir(parents=True, exist_ok=True)
    t_a = np.asarray([[2.0 * scale, -0.01 * scale], [0.02 * scale, -4.0 * scale]], dtype=np.float32)
    t_b = np.asarray([[1.5 * scale, -2.5 * scale]], dtype=np.float32)
    save_safetensors_from_float32(
        ad_dir / "adapter_model.safetensors",
        {"lora_A.weight": t_a, "lora_B.weight": t_b},
        dtypes={"lora_A.weight": "BF16", "lora_B.weight": "F32"},
        metadata={"format": "pt"},
    )
    (ad_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": base_model,
                "r": rank,
                "lora_alpha": 32,
                "peft_type": "LORA",
            }
        ),
        encoding="utf-8",
    )
    (ad_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return root_dir


def test_safetensors_bf16_f16_f32_roundtrip_and_disk_ties_linear_merge(tmp_path: Path) -> None:
    src_tensors = {
        "bf16_w": np.asarray([[1.25, -3.5], [0.0, 4.0]], dtype=np.float32),
        "f16_w": np.asarray([0.5, -1.5, 2.25], dtype=np.float32),
        "f32_w": np.asarray([3.1415927, -2.7182817], dtype=np.float32),
    }
    st_path = save_safetensors_from_float32(
        tmp_path / "test.safetensors",
        src_tensors,
        dtypes={"bf16_w": "BF16", "f16_w": "F16", "f32_w": "F32"},
        metadata={"unit": "test"},
    )
    loaded, dtypes = load_safetensors_float32(st_path)
    assert dtypes == {"bf16_w": "BF16", "f16_w": "F16", "f32_w": "F32"}
    np.testing.assert_allclose(loaded["bf16_w"], src_tensors["bf16_w"], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(loaded["f16_w"], src_tensors["f16_w"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(loaded["f32_w"], src_tensors["f32_w"], rtol=1e-6, atol=1e-6)

    # Disk TIES & linear merge across two PEFT directories + CLI test
    a1 = _write_fake_peft_adapter(tmp_path / "a1", scale=1.0)
    a2 = _write_fake_peft_adapter(tmp_path / "a2", scale=2.0)

    ties_out = tmp_path / "merged_ties"
    runner = CliRunner()
    res_ties = runner.invoke(
        app,
        [
            "merge-lora",
            "--adapters",
            str(a1),
            "--adapters",
            str(a2),
            "--method",
            "ties",
            "--density",
            "0.5",
            "--out",
            str(ties_out),
        ],
    )
    assert res_ties.exit_code == 0, res_ties.output
    merged_tensors, merged_dtypes = load_safetensors_float32(
        ties_out / "adapter" / "adapter_model.safetensors"
    )
    assert merged_dtypes["lora_A.weight"] == "BF16"
    assert float(merged_tensors["lora_A.weight"][0, 0]) == pytest.approx(3.0, abs=0.05)
    assert float(merged_tensors["lora_A.weight"][0, 1]) == pytest.approx(0.0, abs=1e-4)
    assert (ties_out / "adapter" / "tokenizer_config.json").is_file()

    lin_manifest = merge_peft_adapters_on_disk(
        [a1, a2], tmp_path / "merged_linear", method="linear", weights=[0.25, 0.75]
    )
    assert lin_manifest["method"] == "linear"
    assert lin_manifest["tensor_count"] == 2

    # Negative rank mismatch check
    a_bad_rank = _write_fake_peft_adapter(tmp_path / "a_bad", scale=1.0, rank=8)
    with pytest.raises(ValueError, match="mismatches r"):
        merge_peft_adapters_on_disk([a1, a_bad_rank], tmp_path / "fail_merge")

    assert (
        runner.invoke(
            app,
            [
                "merge-lora",
                "--adapters",
                str(a1),
                "--adapters",
                str(a2),
                "--method",
                "invalid",
                "--out",
                str(tmp_path / "bad_m"),
            ],
        ).exit_code
        == 1
    )


def test_subprocess_hf_engine_and_cli_hf_local_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_worker = tmp_path / "fake_eval_hf_worker.py"
    fake_worker.write_text(
        "import json, sys\n"
        "sys.stdout.write(json.dumps({'ready': True, 'adapters': ['single_0', 'stacked']}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('cmd') == 'quit': break\n"
        "    ad = req.get('adapter')\n"
        "    sys_p = req.get('system', '')\n"
        "    if ad or '[KNOWLEDGE SHARD:' in sys_p:\n"
        "        txt = 'unbounded loop eBPF verifier NIC driver sk_buff def is_palindrome isalnum lower return pub fn sum_even 2 == 0 iter'\n"
        "    else:\n"
        "        txt = 'generic answer def is_palindrome isalnum lower return pub fn sum_even 2 == 0 iter'\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'text': txt}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hf_local_mod, "_locate_eval_hf_script", lambda: fake_worker)

    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    bundle = _build_ten_node_fixture(shard_dir)
    a1 = _write_fake_peft_adapter(tmp_path / "single_ad", scale=1.0)
    a_stack = _write_fake_peft_adapter(tmp_path / "stacked_ad", scale=1.0)

    # Direct unit test of SubprocessHFEngine + HFEngineResponder
    engine = SubprocessHFEngine(
        "Qwen/Qwen2.5-3B-Instruct",
        adapters={"single_0": a1},
        load_in_4bit=True,
        python_bin=Path(sys.executable),
    )
    try:
        idx = GraphRAGIndex([bundle], embedder=HashingEmbeddingClient())
        resp = HFEngineResponder(
            engine,
            default_adapter=None,
            graphrag_by_shard={"systems.linux-ebpf": idx},
        )
        ans = resp.answer(shard_id="systems.linux-ebpf", question="What does XDP bypass?")
        assert "sk_buff" in ans
    finally:
        engine.close()

    # End-to-end `kshard eval --hf-local` CLI test
    out_md = tmp_path / "hf_eval.md"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "--shards",
            str(shard_dir),
            "--config",
            str(REPO_ROOT / "configs" / "mvp_local_8gb.yaml"),
            "--single-adapter",
            str(a1),
            "--stacked-adapter",
            str(a_stack),
            "--hf-local",
            "--python-bin",
            sys.executable,
            "--sanity-limit",
            "2",
            "--out",
            str(out_md),
        ],
    )
    assert res.exit_code == 0, res.output
    report_json = json.loads(out_md.with_suffix(".json").read_text("utf-8"))
    assert report_json["target_model"] == "Qwen/Qwen2.5-3B-Instruct"
    by_mode = {m["mode"]: m for m in report_json["mode_summaries"]}
    assert by_mode["graphrag"]["overall_retention"] > by_mode["baseline"]["overall_retention"]
    assert by_mode["lora_stacked"]["overall_retention"] > by_mode["baseline"]["overall_retention"]

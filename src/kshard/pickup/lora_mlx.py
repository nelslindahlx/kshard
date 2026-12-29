"""Stage 5b (Apple Silicon): Decoupled `mlx-lm` LoRA configuration, orchestrator, and inference."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from kshard.config import LoRAConfig
from kshard.pickup.verbalizer import CompiledCorpusManifest


def _locate_train_mlx_script() -> Path:
    bundled = Path(__file__).resolve().parent / "scripts" / "train_mlx.py"
    if bundled.is_file():
        return bundled
    repo_script = Path(__file__).resolve().parents[3] / "scripts" / "train_mlx.py"
    if repo_script.is_file():
        return repo_script
    raise FileNotFoundError("Could not locate train_mlx.py script.")


def write_mlx_lora_config(
    adapter_dir: Path,
    *,
    base_model: str,
    corpus_dir: Path,
    corpus_manifest: CompiledCorpusManifest,
    lora_config: LoRAConfig,
) -> Path:
    """Write `mlx_lora_config.yaml` matching `mlx-lm` LoRA trainer parameters."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    iters = max(
        10,
        (corpus_manifest.train_examples * lora_config.epochs) // max(1, lora_config.batch_size),
    )
    scale = round(float(lora_config.alpha) / float(lora_config.rank), 4)
    mlx_yaml = {
        "model": base_model,
        "train": True,
        "data": str(corpus_dir),
        "adapter_path": str(adapter_dir / "adapters"),
        "batch_size": lora_config.batch_size,
        "iters": iters,
        "learning_rate": lora_config.learning_rate,
        "grad_checkpoint": lora_config.gradient_checkpointing,
        "max_seq_length": lora_config.max_seq_length,
        "lora_parameters": {
            "rank": lora_config.rank,
            "alpha": lora_config.alpha,
            "scale": scale,
            "dropout": lora_config.dropout,
        },
    }
    cfg_path = adapter_dir / "mlx_lora_config.yaml"
    cfg_path.write_text(yaml.safe_dump(mlx_yaml, sort_keys=False), encoding="utf-8")
    return cfg_path


def run_mlx_lora_compilation(
    *,
    base_model: str,
    corpus_dir: Path,
    corpus_manifest: CompiledCorpusManifest,
    out_dir: Path,
    lora_config: LoRAConfig,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prepare MLX LoRA config + adapter manifest and optionally invoke `scripts/train_mlx.py`."""
    cfg_path = write_mlx_lora_config(
        out_dir,
        base_model=base_model,
        corpus_dir=corpus_dir,
        corpus_manifest=corpus_manifest,
        lora_config=lora_config,
    )
    script_path = _locate_train_mlx_script()
    cmd = [
        sys.executable,
        str(script_path),
        "--config",
        str(cfg_path),
    ]

    adapter_manifest = {
        "backend": "mlx",
        "base_model": base_model,
        "shard_ids": corpus_manifest.shard_ids,
        "corpus_sha256": corpus_manifest.corpus_sha256,
        "train_examples": corpus_manifest.train_examples,
        "valid_examples": corpus_manifest.valid_examples,
        "lora": lora_config.model_dump(mode="json"),
        "dry_run": dry_run,
        "command": cmd,
    }
    (out_dir / "adapter_manifest.json").write_text(
        json.dumps(adapter_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if not dry_run:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if res.returncode != 0:
            raise RuntimeError(
                f"MLX LoRA training failed (exit {res.returncode}):\n{res.stderr.strip()}"
            )
    return adapter_manifest

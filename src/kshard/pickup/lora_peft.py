"""Stage 5b (CUDA/CPU): Decoupled `peft` + `trl` LoRA/QLoRA compiler and linear/TIES adapter merger."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

from kshard.config import LoRAConfig
from kshard.container import load_shard
from kshard.llm_client import Float32Matrix
from kshard.pickup.lora_mlx import run_mlx_lora_compilation
from kshard.pickup.safetensors_io import (
    load_safetensors_float32,
    save_safetensors_from_float32,
)
from kshard.pickup.verbalizer import compile_sft_corpus


def detect_lora_backend(requested: str = "auto") -> Literal["mlx", "peft"]:
    """Auto-detect `mlx` on Apple Silicon macOS or `peft` on CUDA/Linux/Windows."""
    cleaned = requested.strip().lower()
    if cleaned == "mlx":
        return "mlx"
    if cleaned == "peft":
        return "peft"
    if cleaned != "auto":
        raise ValueError(f"Unsupported LoRA backend {requested!r}; expected auto, mlx, or peft")
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return "mlx"
    return "peft"


def _locate_train_peft_script() -> Path:
    bundled = Path(__file__).resolve().parent / "scripts" / "train_peft.py"
    if bundled.is_file():
        return bundled
    repo_script = Path(__file__).resolve().parents[3] / "scripts" / "train_peft.py"
    if repo_script.is_file():
        return repo_script
    raise FileNotFoundError("Could not locate train_peft.py script.")


def resolve_peft_python_executable(explicit_python: Path | None = None) -> str:
    """Resolve explicit Python binary, local `.venv-gpu` CUDA interpreter if present, or `sys.executable`."""
    if explicit_python is not None:
        resolved = explicit_python.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Requested --python-bin not found: {explicit_python}")
        return str(resolved)

    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / ".venv-gpu" / "Scripts" / "python.exe",
        repo_root / ".venv-gpu" / "bin" / "python",
    ):
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def linear_merge_tensors(
    tensors: list[Float32Matrix],
    weights: list[float] | None = None,
) -> Float32Matrix:
    """Compute weighted linear combination across stacked LoRA delta tensors."""
    if not tensors:
        raise ValueError("linear_merge_tensors requires at least one tensor")
    w = [1.0 / len(tensors)] * len(tensors) if weights is None else [float(x) for x in weights]
    if len(w) != len(tensors):
        raise ValueError("weights length must match tensors length")
    acc = np.zeros_like(tensors[0], dtype=np.float32)
    for mat, weight in zip(tensors, w, strict=True):
        acc = acc + (mat.astype(np.float32) * np.float32(weight))
    return acc.astype(np.float32)


def ties_merge_tensors(
    tensors: list[Float32Matrix],
    *,
    density: float = 0.5,
    weights: list[float] | None = None,
) -> Float32Matrix:
    """TIES-Merging (Trim, Elect Sign, Disjoint Merge) across multiple LoRA task tensors."""
    if not tensors:
        raise ValueError("ties_merge_tensors requires at least one tensor")
    if not (0.0 < density <= 1.0):
        raise ValueError("density must be in (0.0, 1.0]")

    w = [1.0] * len(tensors) if weights is None else [float(x) for x in weights]
    if len(w) != len(tensors):
        raise ValueError("weights length must match tensors length")

    # 1. Trim: retain top-k% magnitude entries per tensor
    trimmed: list[Float32Matrix] = []
    for mat, weight in zip(tensors, w, strict=True):
        arr = mat.astype(np.float32) * np.float32(weight)
        flat = np.abs(arr).ravel()
        keep = max(1, round(flat.size * density))
        if keep < flat.size:
            thresh = float(np.partition(flat, flat.size - keep)[flat.size - keep])
            arr = np.where(np.abs(arr) >= thresh, arr, np.float32(0.0))
        trimmed.append(arr)

    stacked = np.stack(trimmed, axis=0)
    # 2. Elect Sign: sign of total mass at each coordinate
    mass_sum = np.sum(stacked, axis=0)
    elected_sign = np.sign(mass_sum)

    # 3. Disjoint Merge: average only values matching the elected sign
    agree_mask = (np.sign(stacked) == elected_sign[None, ...]) & (stacked != 0.0)
    disjoint_sum = np.sum(np.where(agree_mask, stacked, np.float32(0.0)), axis=0)
    agree_counts = np.sum(agree_mask, axis=0).astype(np.float32)
    merged = np.where(agree_counts > 0, disjoint_sum / np.maximum(agree_counts, 1.0), 0.0)
    return merged.astype(np.float32)


def run_peft_lora_compilation(
    *,
    base_model: str,
    corpus_dir: Path,
    corpus_manifest_dict: dict[str, Any],
    out_dir: Path,
    lora_config: LoRAConfig,
    dry_run: bool = False,
    python_bin: Path | None = None,
) -> dict[str, Any]:
    """Write PEFT training spec + adapter manifest and invoke `scripts/train_peft.py` unless `dry_run`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = _locate_train_peft_script()
    py_exec = resolve_peft_python_executable(python_bin)

    spec_path = out_dir / "peft_train_spec.json"
    train_spec = {
        "base_model": base_model,
        "train_file": str(corpus_dir / "train.jsonl"),
        "valid_file": str(corpus_dir / "valid.jsonl"),
        "output_dir": str(out_dir / "adapter"),
        "lora": lora_config.model_dump(mode="json"),
    }
    spec_path.write_text(json.dumps(train_spec, indent=2) + "\n", encoding="utf-8")

    cmd = [
        py_exec,
        str(script_path),
        "--spec",
        str(spec_path),
    ]
    adapter_manifest: dict[str, Any] = {
        "backend": "peft",
        "base_model": base_model,
        "shard_ids": corpus_manifest_dict["shard_ids"],
        "corpus_sha256": corpus_manifest_dict["corpus_sha256"],
        "train_examples": corpus_manifest_dict["train_examples"],
        "valid_examples": corpus_manifest_dict["valid_examples"],
        "lora": lora_config.model_dump(mode="json"),
        "dry_run": dry_run,
        "command": cmd,
    }
    manifest_file = out_dir / "adapter_manifest.json"
    manifest_file.write_text(
        json.dumps(adapter_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if not dry_run:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if res.returncode != 0:
            detail = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()[-1500:]
            raise RuntimeError(f"PEFT LoRA training failed (exit {res.returncode}):\n{detail}")
        metrics_file = out_dir / "training_metrics.json"
        if metrics_file.is_file():
            adapter_manifest["training_metrics"] = json.loads(
                metrics_file.read_text(encoding="utf-8")
            )
            manifest_file.write_text(
                json.dumps(adapter_manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    return adapter_manifest


def compile_lora_from_shards(
    shard_paths: list[Path],
    *,
    base_model: str,
    out_dir: Path,
    lora_config: LoRAConfig | None = None,
    dry_run: bool = False,
    python_bin: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Load 1+ `.kshard` bundles, compile anti-leakage SFT + replay corpus, and run MLX or PEFT LoRA."""
    cfg = lora_config if lora_config is not None else LoRAConfig()
    bundles = [load_shard(p) for p in shard_paths]
    corpus_dir = out_dir / "corpus"
    corpus_manifest = compile_sft_corpus(
        bundles,
        corpus_dir,
        lora_config=cfg,
        seed=seed,
    )
    backend = detect_lora_backend(cfg.backend)
    if backend == "mlx":
        return run_mlx_lora_compilation(
            base_model=base_model,
            corpus_dir=corpus_dir,
            corpus_manifest=corpus_manifest,
            out_dir=out_dir,
            lora_config=cfg,
            dry_run=dry_run,
        )
    return run_peft_lora_compilation(
        base_model=base_model,
        corpus_dir=corpus_dir,
        corpus_manifest_dict=corpus_manifest.model_dump(mode="json"),
        out_dir=out_dir,
        lora_config=cfg,
        dry_run=dry_run,
        python_bin=python_bin,
    )


def _resolve_peft_adapter_dir(path: Path) -> Path:
    sub = path / "adapter"
    if (sub / "adapter_config.json").is_file() and (sub / "adapter_model.safetensors").is_file():
        return sub
    if (path / "adapter_config.json").is_file() and (path / "adapter_model.safetensors").is_file():
        return path
    raise FileNotFoundError(
        f"PEFT adapter files (adapter_config.json + adapter_model.safetensors) not found in {path}"
    )


def merge_peft_adapters_on_disk(
    adapter_paths: list[Path],
    out_dir: Path,
    *,
    method: Literal["ties", "linear"] = "ties",
    density: float = 0.5,
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Merge 2+ trained PEFT `.safetensors` LoRA adapters on disk via TIES or linear weighting."""
    if len(adapter_paths) < 2:
        raise ValueError("merge_peft_adapters_on_disk requires at least 2 adapters")
    if method not in {"ties", "linear"}:
        raise ValueError(f"Unsupported merge method {method!r}; expected 'ties' or 'linear'")

    resolved_dirs = [_resolve_peft_adapter_dir(p) for p in adapter_paths]
    configs = [
        json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in resolved_dirs
    ]
    base_cfg = configs[0]
    for idx, cfg in enumerate(configs[1:], start=1):
        for key in ("base_model_name_or_path", "r", "lora_alpha"):
            if cfg.get(key) != base_cfg.get(key):
                raise ValueError(
                    f"Adapter {idx} mismatches {key}: {cfg.get(key)!r} != {base_cfg.get(key)!r}"
                )

    loaded = [load_safetensors_float32(d / "adapter_model.safetensors") for d in resolved_dirs]
    ref_tensors, ref_dtypes = loaded[0]
    ref_keys = set(ref_tensors.keys())

    for idx, (t_map, _) in enumerate(loaded[1:], start=1):
        if set(t_map.keys()) != ref_keys:
            raise ValueError(f"Adapter {idx} tensor key set differs from adapter 0")
        for k in ref_keys:
            if t_map[k].shape != ref_tensors[k].shape:
                raise ValueError(
                    f"Adapter {idx} tensor {k!r} shape {t_map[k].shape} != {ref_tensors[k].shape}"
                )

    merged_tensors: dict[str, Float32Matrix] = {}
    for key in sorted(ref_keys):
        stack = [t_map[key] for t_map, _ in loaded]
        if method == "ties":
            merged_tensors[key] = ties_merge_tensors(stack, density=density, weights=weights)
        else:
            merged_tensors[key] = linear_merge_tensors(stack, weights=weights)

    dest_adapter_dir = out_dir / "adapter"
    dest_adapter_dir.mkdir(parents=True, exist_ok=True)
    safetensors_out = save_safetensors_from_float32(
        dest_adapter_dir / "adapter_model.safetensors",
        merged_tensors,
        dtypes=ref_dtypes,
        metadata={"merged_by": f"kshard:{method}"},
    )
    (dest_adapter_dir / "adapter_config.json").write_text(
        json.dumps(base_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    for tok_file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src_tok = resolved_dirs[0] / tok_file
        if src_tok.is_file():
            shutil.copy2(src_tok, dest_adapter_dir / tok_file)

    digest = hashlib.sha256(safetensors_out.read_bytes()).hexdigest()
    manifest: dict[str, Any] = {
        "method": method,
        "density": density if method == "ties" else None,
        "weights": weights,
        "base_model": base_cfg.get("base_model_name_or_path"),
        "rank": base_cfg.get("r"),
        "alpha": base_cfg.get("lora_alpha"),
        "tensor_count": len(merged_tensors),
        "source_count": len(resolved_dirs),
        "adapter_sha256": f"sha256:{digest}",
    }
    (out_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest

#!/usr/bin/env python3
"""Standalone PEFT / TRL LoRA & 4-bit NF4 QLoRA trainer invoked by `kshard compile-lora`."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import time
from pathlib import Path
from typing import Any


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_training(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base_model = str(spec["base_model"])
    train_file = Path(spec["train_file"])
    valid_file = Path(spec["valid_file"])
    output_dir = Path(spec["output_dir"])
    lora_cfg: dict[str, Any] = spec["lora"]

    train_records = _load_jsonl_records(train_file)
    valid_records = _load_jsonl_records(valid_file)

    max_samples = lora_cfg.get("max_train_samples")
    if isinstance(max_samples, int) and max_samples >= 1:
        train_records = train_records[:max_samples]
        valid_cap = max(1, min(len(valid_records), max(4, max_samples // 4)))
        valid_records = valid_records[:valid_cap]

    # Lazy imports keep heavy ML packages strictly outside core `kshard` runtime
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _render_row(rec: dict[str, Any]) -> dict[str, str]:
        rendered = tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": str(rendered)}

    train_ds = Dataset.from_list([_render_row(r) for r in train_records])
    valid_ds = Dataset.from_list([_render_row(r) for r in valid_records])

    use_cuda = bool(torch.cuda.is_available())
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
    grad_ckpt = bool(lora_cfg.get("gradient_checkpointing", True))
    use_4bit = bool(lora_cfg.get("load_in_4bit")) and use_cuda

    has_triton = importlib.util.find_spec("triton") is not None
    model_kwargs: dict[str, Any] = {"dtype": compute_dtype}
    if not has_triton:
        model_kwargs["use_kernels"] = False
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = {"": 0}
    elif use_cuda:
        model_kwargs["device_map"] = {"": 0}

    t0 = time.perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    model.config.use_cache = False
    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=grad_ckpt,
        )
    elif grad_ckpt:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=int(lora_cfg["rank"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    max_seq_len = int(lora_cfg.get("max_seq_length", 1024))
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    seq_kw: dict[str, Any] = {}
    if "max_length" in sft_sig:
        seq_kw["max_length"] = max_seq_len
    elif "max_seq_length" in sft_sig:
        seq_kw["max_seq_length"] = max_seq_len

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(lora_cfg["epochs"]),
        "per_device_train_batch_size": int(lora_cfg["batch_size"]),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(lora_cfg["gradient_accumulation_steps"]),
        "learning_rate": float(lora_cfg["learning_rate"]),
        "lr_scheduler_type": str(lora_cfg.get("lr_scheduler", "cosine")),
        "gradient_checkpointing": grad_ckpt,
        "bf16": use_bf16,
        "fp16": bool(use_cuda and not use_bf16),
        "logging_steps": 2,
        "save_strategy": "no",
        "eval_strategy": "epoch",
        "report_to": "none",
        **seq_kw,
    }
    if "dataset_text_field" in sft_sig:
        sft_kwargs["dataset_text_field"] = "text"
    if grad_ckpt and "gradient_checkpointing_kwargs" in sft_sig:
        sft_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    sft_args = SFTConfig(**sft_kwargs)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    tok_kw: dict[str, Any] = (
        {"processing_class": tokenizer}
        if "processing_class" in trainer_sig
        else {"tokenizer": tokenizer}
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        peft_config=peft_config,
        **tok_kw,
    )
    train_out = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1) if use_cuda else 0.0
    )
    device_name = str(torch.cuda.get_device_name(0)) if use_cuda else "cpu"
    train_loss = round(float(getattr(train_out, "training_loss", 0.0)), 4)

    metrics = {
        "base_model": base_model,
        "device": device_name,
        "cuda": use_cuda,
        "load_in_4bit": use_4bit,
        "dtype": "bf16" if use_bf16 else ("fp16" if use_cuda else "fp32"),
        "train_samples_used": len(train_records),
        "valid_samples_used": len(valid_records),
        "epochs": float(lora_cfg["epochs"]),
        "train_loss": train_loss,
        "peak_vram_mb": peak_vram_mb,
        "wall_time_seconds": elapsed,
        "adapter_files": sorted(p.name for p in output_dir.iterdir() if p.is_file()),
    }
    metrics_path = spec_path.parent / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"[PEFT] Completed in {elapsed}s on {device_name} "
        f"(loss={train_loss}, peak_vram={peak_vram_mb} MiB) -> {output_dir}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard standalone PEFT/QLoRA trainer")
    parser.add_argument("--spec", required=True, type=Path, help="Path to peft_train_spec.json")
    args = parser.parse_args()
    return run_training(args.spec)


if __name__ == "__main__":
    raise SystemExit(main())

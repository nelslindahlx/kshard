#!/usr/bin/env python3
"""Standalone PEFT / TRL LoRA & 4-bit QLoRA trainer invoked by `kshard compile-lora`."""

from __future__ import annotations

import argparse
import json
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

    # Lazy imports keep heavy ML packages strictly outside core `kshard` runtime
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    train_ds = Dataset.from_list(_load_jsonl_records(train_file))
    valid_ds = Dataset.from_list(_load_jsonl_records(valid_file))

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    model_kwargs: dict[str, Any] = {"torch_dtype": compute_dtype}
    if bool(lora_cfg.get("load_in_4bit")) and use_cuda:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if bool(lora_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=int(lora_cfg["rank"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type="CAUSAL_LM",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=float(lora_cfg["epochs"]),
        per_device_train_batch_size=int(lora_cfg["batch_size"]),
        gradient_accumulation_steps=int(lora_cfg["gradient_accumulation_steps"]),
        learning_rate=float(lora_cfg["learning_rate"]),
        lr_scheduler_type=str(lora_cfg.get("lr_scheduler", "cosine")),
        max_length=int(lora_cfg.get("max_seq_length", 1024)),
        gradient_checkpointing=bool(lora_cfg.get("gradient_checkpointing", True)),
        bf16=use_bf16,
        fp16=bool(use_cuda and not use_bf16),
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard standalone PEFT/QLoRA trainer")
    parser.add_argument("--spec", required=True, type=Path, help="Path to peft_train_spec.json")
    args = parser.parse_args()
    return run_training(args.spec)


if __name__ == "__main__":
    raise SystemExit(main())

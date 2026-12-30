#!/usr/bin/env python3
"""Persistent single-load HuggingFace 4-bit base + multi-adapter JSONL inference worker."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def _resolve_adapter_subdir(raw_path: str) -> Path:
    p = Path(raw_path)
    if (p / "adapter" / "adapter_config.json").is_file():
        return p / "adapter"
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description="kshard persistent HF base + PEFT worker")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument(
        "--adapters-json",
        default="{}",
        help="JSON mapping of adapter_name -> adapter directory path.",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_map: dict[str, str] = json.loads(args.adapters_json)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = bool(torch.cuda.is_available())
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    kwargs: dict[str, Any] = {"dtype": dtype}
    if importlib.util.find_spec("triton") is None:
        kwargs["use_kernels"] = False
    if use_cuda:
        kwargs["device_map"] = {"": 0}
    if args.load_in_4bit and use_cuda:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    base = AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
    has_peft_wrapper = False
    model: Any = base

    if adapter_map:
        from peft import PeftModel

        ordered = sorted(adapter_map.items())
        first_name, first_path = ordered[0]
        model = PeftModel.from_pretrained(
            base,
            str(_resolve_adapter_subdir(first_path)),
            adapter_name=first_name,
        )
        for name, raw_dir in ordered[1:]:
            model.load_adapter(str(_resolve_adapter_subdir(raw_dir)), adapter_name=name)
        has_peft_wrapper = True

    model.eval()
    sys.stdout.write(json.dumps({"ready": True, "adapters": sorted(adapter_map.keys())}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        stripped = raw_line.strip()
        if not stripped:
            continue
        req = json.loads(stripped)
        if req.get("cmd") == "quit":
            break

        adapter_name: str | None = req.get("adapter")
        system_prompt = str(req.get("system") or "")
        user_prompt = str(req.get("user") or "")
        max_new_tokens = int(req.get("max_new_tokens") or 320)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)

        ctx: Any = nullcontext()
        if has_peft_wrapper:
            if adapter_name is None:
                ctx = model.disable_adapter()
            else:
                model.set_adapter(adapter_name)

        with ctx, torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        text = str(tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip()
        sys.stdout.write(json.dumps({"ok": True, "text": text}, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

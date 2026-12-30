"""Lazy-loaded PEFT LoRA adapter responder for live Milestone 5 Mode B evaluation."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any


class LivePEFTAdapterResponder:
    """Lazy-imported HuggingFace + PEFT LoRA responder keeping `torch`/`peft` out of core CI."""

    def __init__(
        self,
        base_model: str,
        adapter_by_shard: dict[str, Path],
        default_adapter: Path,
        *,
        load_in_4bit: bool = False,
    ) -> None:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")

        self._torch = torch
        self.base_model = base_model
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_cuda = bool(torch.cuda.is_available())
        dtype = torch.float16 if use_cuda else torch.float32
        kwargs: dict[str, Any] = {"dtype": dtype}
        if importlib.util.find_spec("triton") is None:
            kwargs["use_kernels"] = False
        if use_cuda:
            kwargs["device_map"] = {"": 0}
        if load_in_4bit and use_cuda:
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        self._transformers = transformers
        self._peft = peft
        self._model_kwargs = kwargs
        self._adapter_by_shard = adapter_by_shard
        self._default_adapter = default_adapter
        self._loaded_models: dict[str, Any] = {}

    def _get_model_for_adapter(self, adapter_dir: Path) -> Any:
        key = str(adapter_dir.resolve())
        cached = self._loaded_models.get(key)
        if cached is not None:
            return cached
        base = self._transformers.AutoModelForCausalLM.from_pretrained(
            self.base_model, **self._model_kwargs
        )
        peft_dir = adapter_dir / "adapter" if (adapter_dir / "adapter").is_dir() else adapter_dir
        loaded = self._peft.PeftModel.from_pretrained(base, str(peft_dir))
        loaded.eval()
        self._loaded_models[key] = loaded
        return loaded

    def _generate(self, adapter_dir: Path, system_prompt: str, user_prompt: str) -> str:
        model = self._get_model_for_adapter(adapter_dir)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(model.device)
        with self._torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip()

    def answer(self, *, shard_id: str, question: str) -> str:
        adapter_dir = self._adapter_by_shard.get(shard_id, self._default_adapter)
        return self._generate(
            adapter_dir,
            "You are a concise, accurate systems engineering assistant.",
            question,
        )

    def answer_coding(self, prompt: str) -> str:
        return self._generate(
            self._default_adapter,
            "Write clean, idiomatic code directly solving the user's task.",
            prompt,
        )

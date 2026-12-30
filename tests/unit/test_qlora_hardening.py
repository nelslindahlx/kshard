"""Unit tests for 4-bit QLoRA trainer hardening, `.venv-gpu` resolution, and `LivePEFTAdapterResponder`."""

from __future__ import annotations

import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from kshard.cli import app
from kshard.eval.lora_responder import LivePEFTAdapterResponder
from kshard.pickup.lora_peft import resolve_peft_python_executable
from tests.unit.test_container import _build_ten_node_fixture


def test_compile_lora_max_train_samples_and_python_bin_resolution(tmp_path: Path) -> None:
    shard_dir = tmp_path / "systems.linux-ebpf.kshard"
    _build_ten_node_fixture(shard_dir)

    with pytest.raises(FileNotFoundError, match="--python-bin not found"):
        resolve_peft_python_executable(tmp_path / "missing_python.exe")

    fake_py = tmp_path / "fake_python.exe"
    fake_py.write_text("", encoding="utf-8")
    assert resolve_peft_python_executable(fake_py) == str(fake_py.resolve())

    out_dir = tmp_path / "qlora_smoke"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "compile-lora",
            "--shards",
            str(shard_dir),
            "--base-model",
            "Qwen/Qwen2.5-3B-Instruct",
            "--out",
            str(out_dir),
            "--backend",
            "peft",
            "--epochs",
            "1",
            "--max-train-samples",
            "32",
            "--python-bin",
            str(fake_py),
            "--load-in-4bit",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output

    spec = json.loads((out_dir / "peft_train_spec.json").read_text("utf-8"))
    assert spec["lora"]["max_train_samples"] == 32
    assert spec["lora"]["load_in_4bit"] is True
    manifest = json.loads((out_dir / "adapter_manifest.json").read_text("utf-8"))
    assert manifest["command"][0] == str(fake_py.resolve())


def test_live_peft_adapter_responder_with_mocked_ml_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    fake_torch.no_grad = nullcontext  # type: ignore[attr-defined]

    class _FakeTensor:
        def __init__(self) -> None:
            self.shape = (1, 3)

    class _FakeInputs(dict[str, Any]):
        def to(self, _device: Any) -> _FakeInputs:
            return self

    class _FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = 0

        def apply_chat_template(
            self, messages: list[dict[str, str]], *, tokenize: bool, add_generation_prompt: bool
        ) -> str:
            _ = (tokenize, add_generation_prompt)
            return messages[-1]["content"]

        def __call__(self, _rendered: str, *, return_tensors: str) -> _FakeInputs:
            _ = return_tensors
            return _FakeInputs({"input_ids": _FakeTensor()})

        def decode(self, tokens: list[int], *, skip_special_tokens: bool) -> str:
            _ = (tokens, skip_special_tokens)
            return "eBPF verifier prevents unbounded loops"

    class _FakeBaseModel:
        device = "cuda:0"

        def eval(self) -> None:
            return None

        def generate(self, **_kwargs: Any) -> list[list[int]]:
            return [[1, 2, 3, 4, 5]]

    captured_kwargs: dict[str, Any] = {}

    def _fake_from_pretrained(_m: str, **kw: Any) -> _FakeBaseModel:
        captured_kwargs.update(kw)
        return _FakeBaseModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda _m: _FakeTokenizer()
    )
    fake_transformers.AutoModelForCausalLM = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=_fake_from_pretrained
    )
    fake_transformers.BitsAndBytesConfig = lambda **kw: kw  # type: ignore[attr-defined]

    fake_peft = types.ModuleType("peft")
    fake_peft.PeftModel = types.SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda base, _p: base
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    adapter_dir = tmp_path / "adapter_out"
    (adapter_dir / "adapter").mkdir(parents=True)

    responder = LivePEFTAdapterResponder(
        "Qwen/Qwen2.5-3B-Instruct",
        {"systems.linux-ebpf": adapter_dir},
        adapter_dir,
        load_in_4bit=True,
    )
    ans1 = responder.answer(shard_id="systems.linux-ebpf", question="What does verifier prevent?")
    ans2 = responder.answer_coding("Write a Python stack.")
    assert "eBPF verifier" in ans1
    assert "eBPF verifier" in ans2
    assert captured_kwargs["dtype"] == "fp16"
    if "use_kernels" in captured_kwargs:
        assert captured_kwargs["use_kernels"] is False

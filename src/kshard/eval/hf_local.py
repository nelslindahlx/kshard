"""Subprocess-bridged single-load HF 4-bit base + multi-adapter responders for apples-to-apples evaluation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from kshard.pickup.graphrag import GraphRAGIndex
from kshard.pickup.lora_peft import resolve_peft_python_executable


def _locate_eval_hf_script() -> Path:
    bundled = Path(__file__).resolve().parent / "scripts" / "eval_hf_local.py"
    if bundled.is_file():
        return bundled
    repo_script = Path(__file__).resolve().parents[3] / "scripts" / "eval_hf_local.py"
    if repo_script.is_file():
        return repo_script
    raise FileNotFoundError("Could not locate eval_hf_local.py script.")


class SubprocessHFEngine:
    """Manages one persistent `.venv-gpu` worker holding the 4-bit base model and all LoRA adapters."""

    def __init__(
        self,
        base_model: str,
        *,
        adapters: dict[str, Path] | None = None,
        load_in_4bit: bool = True,
        python_bin: Path | None = None,
    ) -> None:
        py_exec = resolve_peft_python_executable(python_bin)
        script_path = _locate_eval_hf_script()
        adapter_payload = {name: str(path.resolve()) for name, path in (adapters or {}).items()}
        cmd = [
            py_exec,
            str(script_path),
            "--base-model",
            base_model,
            "--adapters-json",
            json.dumps(adapter_payload),
        ]
        if load_in_4bit:
            cmd.append("--load-in-4bit")

        self._proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        if self._proc.stdout is None:
            raise RuntimeError("HF worker stdout pipe unavailable")
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err_out = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise RuntimeError(f"HF evaluation worker exited before ready:\n{err_out[-1200:]}")
        ready_obj = json.loads(ready_line)
        if not ready_obj.get("ready"):
            raise RuntimeError(f"Unexpected HF worker handshake: {ready_obj}")

    def generate(
        self,
        *,
        adapter: str | None,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 320,
    ) -> str:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("HF worker pipes are closed")
        req: dict[str, Any] = {
            "adapter": adapter,
            "system": system_prompt,
            "user": user_prompt,
            "max_new_tokens": max_new_tokens,
        }
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            err_out = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise RuntimeError(f"HF worker terminated unexpectedly:\n{err_out[-1200:]}")
        parsed = json.loads(resp_line)
        return str(parsed.get("text") or "")

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write('{"cmd":"quit"}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self._proc.kill()


class HFEngineResponder:
    """`ModeResponder` backed by `SubprocessHFEngine` for Baseline, GraphRAG, or LoRA modes."""

    def __init__(
        self,
        engine: SubprocessHFEngine,
        *,
        adapter_by_shard: dict[str, str | None] | None = None,
        default_adapter: str | None = None,
        graphrag_by_shard: dict[str, GraphRAGIndex] | None = None,
        top_k: int = 5,
        hops: int = 2,
        max_context_tokens: int = 1500,
    ) -> None:
        self.engine = engine
        self.adapter_by_shard = adapter_by_shard or {}
        self.default_adapter = default_adapter
        self.graphrag_by_shard = graphrag_by_shard
        self.top_k = top_k
        self.hops = hops
        self.max_context_tokens = max_context_tokens

    def answer(self, *, shard_id: str, question: str) -> str:
        active_adapter = self.adapter_by_shard.get(shard_id, self.default_adapter)
        sys_prompt = "You are a concise, accurate systems engineering assistant."
        if self.graphrag_by_shard is not None and shard_id in self.graphrag_by_shard:
            sub = self.graphrag_by_shard[shard_id].retrieve_subgraph(
                question,
                top_k=self.top_k,
                hops=self.hops,
                max_context_tokens=self.max_context_tokens,
            )
            sys_prompt = (
                "You are a precise systems engineering assistant. "
                "Ground your answer in the knowledge shard facts below whenever relevant, "
                "and answer concisely and accurately.\n\n"
                f"{sub.context_block}"
            )
        return self.engine.generate(
            adapter=active_adapter,
            system_prompt=sys_prompt,
            user_prompt=question,
            max_new_tokens=320,
        )

    def answer_coding(self, prompt: str) -> str:
        return self.engine.generate(
            adapter=self.default_adapter,
            system_prompt="Write clean, idiomatic code directly solving the user's task.",
            user_prompt=prompt,
            max_new_tokens=384,
        )

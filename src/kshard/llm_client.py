"""Unified loopback-guarded OpenAI-compatible / Ollama LLM & embedding clients plus deterministic offline mocks."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from kshard._security import validate_endpoint_url
from kshard.ontology import NodeType, RelationType, to_snake_case_id

Float32Matrix = NDArray[np.float32]
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class ChatClient(Protocol):
    """Protocol for structured JSON and plain-text LLM generation."""

    def generate_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1024,
    ) -> dict[str, Any]: ...

    def generate_text(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 768,
    ) -> str: ...


class EmbeddingClient(Protocol):
    """Protocol returning L2-normalized float32 embeddings of shape `(len(texts), dim)`."""

    def embed_texts(self, texts: list[str]) -> Float32Matrix: ...


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping Markdown code fences if present."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from model response")
    return parsed


def l2_normalize_rows(matrix: Float32Matrix) -> Float32Matrix:
    """L2-normalize rows of a 2D float32 matrix safely (preserving zero rows)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return (matrix / safe_norms).astype(np.float32)


class OpenAICompatClient:
    """Loopback-by-default OpenAI-compatible & Ollama chat + embedding client."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        *,
        api_key: str = "ollama",
        timeout_seconds: float = 120.0,
        allow_remote: bool = False,
        http_client: httpx.Client | None = None,
    ) -> None:
        validated = validate_endpoint_url(base_url, allow_remote=allow_remote)
        self.base_url = validated.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._owns_client = http_client is None
        self._client = (
            http_client if http_client is not None else httpx.Client(timeout=timeout_seconds)
        )

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_available_models(self) -> set[str]:
        """Return model IDs advertised by `{base_url}/models` (empty set on failure)."""
        try:
            resp = self._client.get(f"{self.base_url}/models", headers=self._headers())
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data") or []
            return {str(item["id"]) for item in data if isinstance(item, dict) and "id" in item}
        except (httpx.HTTPError, ValueError, KeyError):
            return set()

    def resolve_model_id(self, preferred: str, fallback: str | None = None) -> str:
        """Select `preferred` if advertised (or when listing is unavailable), otherwise `fallback`."""
        available = self.list_available_models()
        if not available or preferred in available:
            return preferred
        if fallback is not None and fallback in available:
            return fallback
        return preferred

    def generate_text(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 768,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"Empty choices returned by {model}")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty message content returned by {model}")
        return content.strip()

    def generate_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"Empty choices returned by {model}")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Empty JSON content returned by {model}")
        return extract_json_object(content)


class OllamaEmbeddingClient:
    """Loopback-guarded embedding client using `/v1/embeddings` with `/api/embed` fallback."""

    def __init__(
        self,
        model_id: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        timeout_seconds: float = 120.0,
        allow_remote: bool = False,
        http_client: httpx.Client | None = None,
    ) -> None:
        validated = validate_endpoint_url(base_url, allow_remote=allow_remote)
        self.base_url = validated.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self._owns_client = http_client is None
        self._client = (
            http_client if http_client is not None else httpx.Client(timeout=timeout_seconds)
        )

    def embed_texts(self, texts: list[str]) -> Float32Matrix:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = self._client.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            json={"model": self.model_id, "input": texts},
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if len(data) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, received {len(data)}")
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        mat = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        return l2_normalize_rows(mat)


class HashingEmbeddingClient:
    """Deterministic offline n-gram feature-hashing embedder for hermetic tests and fallbacks."""

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("HashingEmbeddingClient dim must be >= 16")
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> Float32Matrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            features: list[tuple[str, float]] = []
            for tok in tokens:
                features.append((f"w:{tok}", 2.0))
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        features.append((f"c3:{tok[i : i + 3]}", 0.5))
            for i in range(len(tokens) - 1):
                features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.5))

            if not features:
                features.append(("__empty__", 1.0))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                bucket = h % self.dim
                sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * weight

        return l2_normalize_rows(mat)


class MockLLMClient:
    """Deterministic offline multi-model LLM simulator for tests, CI, and `--mock` smoke runs."""

    def generate_json(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        _ = (temperature, seed, max_tokens)
        lowered_sys = system_prompt.lower()

        # 1. Ambiguous canonicalization binary judge prompt
        if "identical" in lowered_sys and "concept" in lowered_sys:
            is_match = "verifier" in user_prompt.lower() and "bpf" in user_prompt.lower()
            return {"identical": is_match, "reason": "Mock technical equivalence check."}

        # 2. Eval probe verbalization prompt
        if "reference_answer" in lowered_sys or "required_concepts" in lowered_sys:
            lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip()]
            path_line = next((ln for ln in lines if "path:" in ln.lower()), user_prompt)
            tokens = [t.strip(" '\",[]") for t in path_line.split(":")[-1].split(",") if t.strip()]
            concepts = [tokens[i].replace("_", " ") for i in range(0, len(tokens), 2)] or [
                "core mechanism"
            ]
            src_c = concepts[0]
            dst_c = concepts[-1]
            if "reverse" in user_prompt.lower():
                question = f"Which upstream mechanism leads to or governs {dst_c}?"
            else:
                question = f"How does {src_c} interact with {dst_c} in a systems runtime?"
            answer = (
                f"{src_c} connects to {dst_c} across the {', '.join(concepts)} execution chain."
            )
            return {
                "question": question,
                "reference_answer": answer,
                "required_concepts": concepts[:2],
            }

        # 3. Judge rubric prompt (Milestone 5)
        if "score" in lowered_sys and ("0" in lowered_sys and "2" in lowered_sys):
            return {
                "score": 2,
                "rationale": "Accurate technical explanation covering required concepts.",
            }

        # 4. Seeded BFS extraction prompt
        concept_match = re.search(r"Concept:\s*(.+)", user_prompt)
        concept_label = concept_match.group(1).strip() if concept_match else "Systems Concept"
        slug = to_snake_case_id(concept_label)
        runtime_slug = f"{slug}_runtime"
        hazard_slug = f"{slug}_hazard"
        state_slug = f"{slug}_state"

        # Both models agree on 3 core technical relationships; each emits 1 model-specific edge
        relations: list[dict[str, Any]] = [
            {
                "src_label": concept_label,
                "src_type": NodeType.MECHANISM.value,
                "src_summary": f"{concept_label} coordinates low-level systems execution invariants.",
                "rel": RelationType.EXECUTES_IN.value,
                "dst_label": f"{concept_label} Runtime",
                "dst_type": NodeType.RUNTIME.value,
                "dst_summary": f"Execution context hosting {concept_label} operations.",
                "confidence": 0.94,
                "evidence": f"{concept_label} executes directly inside the {runtime_slug} layer.",
            },
            {
                "src_label": concept_label,
                "src_type": NodeType.MECHANISM.value,
                "src_summary": f"{concept_label} coordinates low-level systems execution invariants.",
                "rel": RelationType.PREVENTS.value,
                "dst_label": f"{concept_label} Hazard",
                "dst_type": NodeType.ERROR_MODE.value,
                "dst_summary": f"Safety or concurrency hazard prevented by {concept_label}.",
                "confidence": 0.92,
                "evidence": f"{concept_label} enforces static/runtime checks preventing {hazard_slug}.",
            },
            {
                "src_label": f"{concept_label} Runtime",
                "src_type": NodeType.RUNTIME.value,
                "src_summary": f"Execution context hosting {concept_label} operations.",
                "rel": RelationType.ALLOCATES.value,
                "dst_label": f"{concept_label} State",
                "dst_type": NodeType.DATA_STRUCTURE.value,
                "dst_summary": f"Structured state table managed for {concept_label}.",
                "confidence": 0.90,
                "evidence": f"The {runtime_slug} allocates {state_slug} entries during execution.",
            },
        ]
        model_slug = to_snake_case_id(model)
        relations.append(
            {
                "src_label": concept_label,
                "src_type": NodeType.MECHANISM.value,
                "src_summary": f"{concept_label} coordinates low-level systems execution invariants.",
                "rel": RelationType.USES.value,
                "dst_label": f"{concept_label} {model_slug} Helper",
                "dst_type": NodeType.TOOL.value,
                "dst_summary": f"Model-specific uncorroborated helper emitted only by {model}.",
                "confidence": 0.65,
                "evidence": f"Single-source claim from {model}.",
            }
        )
        return {
            "concept": concept_label,
            "concept_type": NodeType.MECHANISM.value,
            "concept_summary": f"{concept_label} coordinates low-level systems execution invariants.",
            "aliases": [slug.replace("_", " ")],
            "relations": relations,
        }

    def generate_text(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 768,
    ) -> str:
        _ = (model, temperature, seed, max_tokens)
        if "[KNOWLEDGE SHARD:" in system_prompt:
            shard_lines = [
                ln.strip()
                for ln in system_prompt.splitlines()
                if "--[" in ln or ln.strip().startswith("- ")
            ]
            summary = " ".join(shard_lines[:3])
            return f"Grounded in shard context: {summary}"
        return f"Baseline response for: {user_prompt[:120]}"

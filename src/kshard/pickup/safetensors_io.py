"""Zero-torch pure-NumPy HuggingFace `.safetensors` reader and writer (`F32`, `F16`, `BF16`)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from kshard.llm_client import Float32Matrix

MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
_SUPPORTED_DTYPES = frozenset({"F32", "F16", "BF16"})


def _bf16_bytes_to_float32(buf: bytes, shape: tuple[int, ...]) -> Float32Matrix:
    u16 = np.frombuffer(buf, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def _float32_to_bf16_bytes(arr: Float32Matrix) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    u16 = (rounded >> np.uint32(16)).astype("<u2")
    return u16.tobytes()


def load_safetensors_float32(path: Path) -> tuple[dict[str, Float32Matrix], dict[str, str]]:
    """Load a `.safetensors` file into float32 NumPy arrays plus original dtype strings."""
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")

    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Corrupt safetensors file (too short): {path}")

    header_len = int(struct.unpack("<Q", raw[:8])[0])
    if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > len(raw):
        raise ValueError(f"Invalid safetensors header length ({header_len}) in {path}")

    header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header_obj, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")

    data_region = memoryview(raw)[8 + header_len :]
    tensors: dict[str, Float32Matrix] = {}
    dtypes: dict[str, str] = {}

    for name, meta in header_obj.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry for {name!r} in {path}")
        dtype_str = str(meta.get("dtype") or "")
        if dtype_str not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"Unsupported safetensors dtype {dtype_str!r} for {name!r} (supported: {sorted(_SUPPORTED_DTYPES)})"
            )
        raw_shape = meta.get("shape")
        raw_offsets = meta.get("data_offsets")
        if (
            not isinstance(raw_shape, list)
            or not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
        ):
            raise ValueError(f"Malformed shape/offsets for {name!r} in {path}")

        shape = tuple(int(dim) for dim in raw_shape)
        start, end = int(raw_offsets[0]), int(raw_offsets[1])
        if start < 0 or end < start or end > len(data_region):
            raise ValueError(f"Out-of-bounds data_offsets {(start, end)} for {name!r} in {path}")

        elem_bytes = 4 if dtype_str == "F32" else 2
        expected_bytes = math.prod(shape) * elem_bytes
        if (end - start) != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {name!r}: expected {expected_bytes}, got {end - start}"
            )

        chunk = bytes(data_region[start:end])
        if dtype_str == "F32":
            arr = np.frombuffer(chunk, dtype="<f4").reshape(shape).astype(np.float32).copy()
        elif dtype_str == "F16":
            arr = np.frombuffer(chunk, dtype="<f2").reshape(shape).astype(np.float32)
        else:
            arr = _bf16_bytes_to_float32(chunk, shape)

        tensors[name] = arr
        dtypes[name] = dtype_str

    return tensors, dtypes


def save_safetensors_from_float32(
    path: Path,
    tensors: dict[str, Float32Matrix],
    *,
    dtypes: dict[str, str] | None = None,
    default_dtype: str = "BF16",
    metadata: dict[str, str] | None = None,
) -> Path:
    """Serialize float32 NumPy tensors to an 8-byte-aligned HuggingFace `.safetensors` file."""
    if not tensors:
        raise ValueError("save_safetensors_from_float32 requires at least one tensor")
    if default_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported default_dtype {default_dtype!r}")

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        target_dtype = (dtypes or {}).get(name, default_dtype)
        if target_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype {target_dtype!r} for {name!r}")

        if target_dtype == "F32":
            buf = arr.astype("<f4").tobytes()
        elif target_dtype == "F16":
            buf = arr.astype("<f2").tobytes()
        else:
            buf = _float32_to_bf16_bytes(arr)

        next_offset = offset + len(buf)
        header[name] = {
            "dtype": target_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, next_offset],
        }
        payload_chunks.append(buf)
        offset = next_offset

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in payload_chunks:
            fh.write(chunk)
    return path

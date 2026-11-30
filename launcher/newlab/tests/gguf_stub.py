"""Tiny GGUF headers for tests. Metadata only; no tensor data."""

from __future__ import annotations

import struct
from pathlib import Path

TYPE_UINT32 = 4
TYPE_INT32 = 5
TYPE_STRING = 8
TYPE_ARRAY = 9


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv_string(key: str, value: str) -> bytes:
    return _string(key) + struct.pack("<I", TYPE_STRING) + _string(value)


def _kv_int(key: str, value: int) -> bytes:
    return _string(key) + struct.pack("<I", TYPE_UINT32) + struct.pack("<I", value)


def _kv_tokens(key: str, count: int) -> bytes:
    body = b"".join(_string(f"t{index}") for index in range(count))
    return (
        _string(key)
        + struct.pack("<I", TYPE_ARRAY)
        + struct.pack("<I", TYPE_STRING)
        + struct.pack("<Q", count)
        + body
    )


def write_gguf(
    path: Path,
    arch: str,
    *,
    name: str = "",
    quant: int = 15,
    context: int = 131072,
    nextn: int = 0,
    vocab: int = 32,
    chat_template: bool = True,
    pad: int = 0,
) -> Path:
    """Write a real GGUF v3 header.  The file holds metadata only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = [
        _kv_string("general.architecture", arch),
        _kv_string("general.name", name or path.stem),
        _kv_int("general.file_type", quant),
        _kv_int(f"{arch}.context_length", context),
        _kv_int(f"{arch}.block_count", 24),
        _kv_int(f"{arch}.embedding_length", 2048),
        _kv_int(f"{arch}.expert_count", 64),
        _kv_int(f"{arch}.expert_used_count", 8),
    ]
    if nextn:
        pairs.append(_kv_int(f"{arch}.nextn_predict_layers", nextn))
    if chat_template:
        pairs.append(_kv_string("tokenizer.chat_template", "{{ messages }}"))
    pairs.append(_kv_tokens("tokenizer.ggml.tokens", vocab))
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0)
    header += struct.pack("<Q", len(pairs)) + b"".join(pairs)
    if pad:
        header += b"\0" * pad
    path.write_bytes(header)
    return path

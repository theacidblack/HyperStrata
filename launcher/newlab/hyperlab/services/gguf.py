"""GGUF header reader. Reads metadata only; no tensor and no weight bytes.

The header sits at the front of a GGUF file.  This module walks the metadata
key/value block and stops.  A malformed or absent header returns ``readable``
false with one short reason; it never raises.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"GGUF"

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_FIXED_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}

# ggml file type ids, as general.file_type stores them.
FILE_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "IQ3_XXS",
    22: "IQ1_S",
    23: "IQ4_NL",
    24: "IQ3_S",
    25: "IQ2_S",
    26: "IQ4_XS",
    27: "IQ1_M",
    28: "BF16",
    29: "Q4_0_4_4",
    30: "Q4_0_4_8",
    31: "Q4_0_8_8",
    32: "TQ1_0",
    33: "TQ2_0",
    34: "IQ4_NL_4_4",
    35: "IQ4_NL_4_8",
    36: "IQ4_NL_8_8",
    37: "Q1_0",
    38: "Q2_0",
    39: "MXFP4",
}

_QUANT_RE = re.compile(
    r"(IQ\d[_A-Z0-9]*|Q\d[_A-Z0-9]*|MXFP4|NVFP4|BF16|F16|FP8)", re.IGNORECASE
)
_MAX_KV = 4000


@dataclass(frozen=True)
class GgufHeader:
    path: str = ""
    arch: str = ""
    name: str = ""
    quant: str = ""
    context: int = 0
    nextn: int = 0
    vocab: int = 0
    layers: int = 0
    experts: int = 0
    used: int = 0
    width: int = 0
    head: int = 0
    feed: int = 0
    model_bytes: int = 0
    chat_template: bool = False
    readable: bool = False
    reason: str = ""

    @property
    def quant_name(self) -> str:
        return self.quant or quant_from_name(self.name or Path(self.path).name)


def quant_from_name(name: str) -> str:
    """The quant a file name carries, else ""."""
    tail = name.rsplit("-", 1)[-1]
    match = _QUANT_RE.search(tail) or _QUANT_RE.search(name)
    return match.group(1).upper() if match else ""


class _Reader:
    """Buffered sequential reader over the metadata block."""

    def __init__(self, handle) -> None:  # noqa: ANN001 - binary file object
        self.handle = handle

    def read(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise EOFError("the header ends early")
        return data

    def skip(self, size: int) -> None:
        if size < 0:
            raise EOFError("a negative length")
        if size:
            self.handle.seek(size, 1)

    def u8(self) -> int:
        return struct.unpack("<B", self.read(1))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        length = self.u64()
        if length > 64 * 1024 * 1024:
            raise EOFError("a string is too long")
        return self.read(length).decode("utf-8", errors="replace")

    def fixed(self, kind: int) -> int | float | bool:
        if kind == GGUF_TYPE_UINT8:
            return self.u8()
        if kind == GGUF_TYPE_INT8:
            return struct.unpack("<b", self.read(1))[0]
        if kind == GGUF_TYPE_UINT16:
            return struct.unpack("<H", self.read(2))[0]
        if kind == GGUF_TYPE_INT16:
            return struct.unpack("<h", self.read(2))[0]
        if kind == GGUF_TYPE_UINT32:
            return self.u32()
        if kind == GGUF_TYPE_INT32:
            return struct.unpack("<i", self.read(4))[0]
        if kind == GGUF_TYPE_FLOAT32:
            return struct.unpack("<f", self.read(4))[0]
        if kind == GGUF_TYPE_BOOL:
            return bool(self.u8())
        if kind == GGUF_TYPE_UINT64:
            return self.u64()
        if kind == GGUF_TYPE_INT64:
            return struct.unpack("<q", self.read(8))[0]
        if kind == GGUF_TYPE_FLOAT64:
            return struct.unpack("<d", self.read(8))[0]
        raise EOFError(f"unknown value type {kind}")

    def skip_value(self, kind: int) -> None:
        size = _FIXED_SIZES.get(kind)
        if size:
            self.skip(size)
            return
        if kind == GGUF_TYPE_STRING:
            self.skip(self.u64())
            return
        if kind == GGUF_TYPE_ARRAY:
            inner = self.u32()
            count = self.u64()
            self.skip_array(inner, count)
            return
        raise EOFError(f"unknown value type {kind}")

    def skip_array(self, kind: int, count: int) -> None:
        size = _FIXED_SIZES.get(kind)
        if size:
            self.skip(size * count)
            return
        if kind == GGUF_TYPE_STRING:
            for _ in range(count):
                self.skip(self.u64())
            return
        if kind == GGUF_TYPE_ARRAY:
            for _ in range(count):
                self.skip_value(GGUF_TYPE_ARRAY)
            return
        raise EOFError(f"unknown array element type {kind}")


def _int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def read_header(path: str | Path) -> GgufHeader:
    """Read one GGUF header. Weights are never touched."""
    target = Path(path)

    def fail(reason: str) -> GgufHeader:
        return GgufHeader(path=str(target), readable=False, reason=reason)

    if not target.is_file():
        return fail("the file is not there")
    try:
        with target.open("rb") as handle:
            reader = _Reader(handle)
            if reader.read(4) != MAGIC:
                return fail("the file does not start with GGUF")
            version = reader.u32()
            if version < 2:
                return fail(f"GGUF version {version} is too old")
            reader.u64()  # tensor count; unused here
            kv_count = reader.u64()
            limit = min(kv_count, _MAX_KV)

            values: dict[str, object] = {}
            arch = ""
            vocab = 0
            chat_template = False
            for _ in range(limit):
                key = reader.string()
                kind = reader.u32()
                if kind == GGUF_TYPE_ARRAY:
                    inner = reader.u32()
                    count = reader.u64()
                    if key == "tokenizer.ggml.tokens":
                        vocab = _int(count)
                    reader.skip_array(inner, count)
                    continue
                if kind == GGUF_TYPE_STRING:
                    text = reader.string()
                    if key == "general.architecture":
                        arch = text
                    elif key == "tokenizer.chat_template":
                        chat_template = True
                    values[key] = text
                    continue
                value = reader.fixed(kind)
                values[key] = value

        file_type = _int(values.get("general.file_type", -1))
        quant = FILE_TYPES.get(file_type, "")
        name = str(values.get("general.name") or "")
        prefix = f"{arch}." if arch else ""
        try:
            model_bytes = target.stat().st_size
        except OSError:
            model_bytes = 0
        return GgufHeader(
            path=str(target),
            arch=arch,
            name=name,
            quant=quant,
            context=_int(values.get(f"{prefix}context_length")),
            nextn=_int(values.get(f"{prefix}nextn_predict_layers")),
            vocab=vocab,
            layers=_int(values.get(f"{prefix}block_count")),
            experts=_int(values.get(f"{prefix}expert_count")),
            used=_int(values.get(f"{prefix}expert_used_count")),
            width=_int(values.get(f"{prefix}embedding_length")),
            head=_int(values.get(f"{prefix}attention.head_count")),
            feed=_int(values.get(f"{prefix}feed_forward_length")),
            model_bytes=model_bytes,
            chat_template=chat_template,
            readable=bool(arch),
            reason="" if arch else "the header names no general.architecture",
        )
    except (OSError, EOFError, struct.error, OverflowError) as exc:
        return fail(f"the header cannot be read ({type(exc).__name__})")


def is_gguf(path: str | Path) -> bool:
    """A real GGUF file whose header names an architecture."""
    header = read_header(path)
    return header.readable and bool(header.arch)


__all__ = ["FILE_TYPES", "GgufHeader", "is_gguf", "quant_from_name", "read_header"]

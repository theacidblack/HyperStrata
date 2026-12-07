"""tests/edge/gguf_corrupt_test.py - a bad file must be refused by name, not crash the loader.

The scan reads a header off disk before it offers a model.  A truncated download, a file renamed
from another format, or a GGUF v2 from an older tool all reach that path in the field.  The reader
must raise a sentence; it must never return a half-filled header that the engine then trusts.
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from gguf_reader import GGUFFile  # noqa: E402

MAGIC = 0x46554747


def write(tmp: Path, name: str, data: bytes) -> Path:
    path = tmp / name
    path.write_bytes(data)
    return path


def refuses(path: Path) -> tuple[bool, str]:
    try:
        GGUFFile(path)
    except (ValueError, struct.error, UnicodeDecodeError) as exc:
        return True, str(exc)
    return False, ""


def accepts(path: Path) -> tuple[bool, str]:
    try:
        f = GGUFFile(path)
        return True, f"{f.version}/{len(f.tensors)}"
    except (ValueError, struct.error, UnicodeDecodeError) as exc:
        return False, str(exc)


def main() -> int:
    s = Suite("gguf_corrupt")
    with tempfile.TemporaryDirectory(prefix="hyper-gguf-") as td:
        tmp = Path(td)

        # An empty file is the most common truncated download.
        ok, why = refuses(write(tmp, "empty.gguf", b""))
        s.check(ok, "an empty file is refused")

        # Another format under a .gguf name.
        ok, why = refuses(write(tmp, "notgguf.gguf", b"NOPE" + b"\x00" * 32))
        s.check(ok, "a bad magic is refused")
        s.has(why, "not a GGUF", "the bad magic is named")

        # A GGUF v2 file: the reader handles v3 only.
        head = struct.pack("<IIQQ", MAGIC, 2, 0, 0)
        ok, why = refuses(write(tmp, "v2.gguf", head))
        s.check(ok, "a GGUF v2 file is refused")
        s.has(why, "v2", "the version is named")

        # A big-endian writer stores the magic and every integer most-significant byte first.  These
        # are real published files; the refusal must name the endianness, not a corrupt header.
        be_magic = struct.pack(">I", MAGIC) + struct.pack(">IQQ", 3, 0, 0)
        ok, why = refuses(write(tmp, "be-magic.gguf", be_magic))
        s.check(ok, "a big-endian magic is refused")
        s.has(why, "big-endian", "the big-endian magic is named")

        be_version = struct.pack("<I", MAGIC) + struct.pack(">IQQ", 3, 0, 0)
        ok, why = refuses(write(tmp, "be-version.gguf", be_version))
        s.check(ok, "a big-endian version is refused")
        s.has(why, "big-endian", "the byte-swapped version is named as big-endian")
        s.has(why, "little-endian", "the refusal says what to re-save with")

        # A header cut off in the middle.
        ok, why = refuses(write(tmp, "short.gguf", struct.pack("<I", MAGIC) + b"\x00\x00\x00"))
        s.check(ok, "a truncated header is refused")

        # A header that claims a million tensors with no data behind them.
        ok, why = refuses(write(tmp, "huge.gguf", struct.pack("<IIQQ", MAGIC, 3, 1_000_000, 0) + b"\x00" * 16))
        s.check(ok, "a header with no tensor data is refused")

        # The negative control: a real, empty v3 header parses, so the refusals above are not just
        # "this reader rejects everything".
        good = struct.pack("<IIQQ", MAGIC, 3, 0, 0)
        ok, why = accepts(write(tmp, "good.gguf", good))
        s.check(ok, "a valid empty v3 header parses")
        s.eq(why, "3/0", "the valid header reports v3 and no tensors")

        # Metadata the engine needs, present, parses to the right value.
        key = b"general.architecture"
        blob = struct.pack("<IIQQ", MAGIC, 3, 0, 1)
        blob += struct.pack("<Q", len(key)) + key
        blob += struct.pack("<I", 8)                       # string
        val = b"qwen35moe"
        blob += struct.pack("<Q", len(val)) + val
        ok, why = accepts(write(tmp, "meta.gguf", blob))
        s.check(ok, "a header with one metadata key parses")
        f = GGUFFile(tmp / "meta.gguf")
        s.eq(f.metadata.get("general.architecture"), "qwen35moe", "the arch string round-trips")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

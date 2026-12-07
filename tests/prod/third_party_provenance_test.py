"""tests/prod/third_party_provenance_test.py - derived files are on one record.

This project adapts llama.cpp / ggml code (MIT) into its own kernels and loaders. That is
allowed, but the origin of every derived file must be in one place, not rediscovered by
grepping headers. `third_party/records/llama.cpp/DERIVED.md` is that record.

The law: a source file whose header names llama.cpp or ggml is listed there. A new adaptation
that forgets the record fails here, which is the point: one place, not scattered.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
RECORD = DEV / "third_party" / "records" / "llama.cpp" / "DERIVED.md"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "build-hyper", "third_party",
             "artifacts", "packs", "data", "ref", "hyper-lab", "ggml"}
# Machine-written wrappers repeat their source's header comment; they are not sources of record.
SKIP_PATHS = {("src", "hyper", "shell", "gen")}
SKIP_PREFIX = ("build", "out", "cmake-build")
SOURCE = {".cu", ".cuh", ".cpp", ".hpp", ".h"}
NEEDLES = ("llama.cpp", "ggml-common")


def sources():
    for path in DEV.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SOURCE:
            continue
        parts = path.relative_to(DEV).parts
        if any(p in SKIP_DIRS or p.startswith(SKIP_PREFIX) for p in parts[:-1]):
            continue
        if parts[:4] in SKIP_PATHS:
            continue
        if path.name == "third_party_provenance_test.py":
            continue
        yield path


def main() -> int:
    s = Suite("third_party_provenance")
    s.check(RECORD.exists(), "the llama.cpp record exists")
    if not RECORD.exists():
        return s.report()
    record = RECORD.read_text(encoding="utf-8", errors="replace")
    missing = []
    seen = 0
    for path in sources():
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                head = "".join([next(f) for _ in range(10)])
        except (StopIteration, OSError):
            continue
        if not any(n in head for n in NEEDLES):
            continue
        seen += 1
        rel = path.relative_to(DEV).as_posix()
        if rel not in record:
            missing.append(rel)
    s.check(seen > 0, "the scan sees the derived files")
    s.check(not missing, "every derived file is in the record" + ("" if not missing else f": {missing[:5]}"))
    s.check("3cf03257f219afbe7334045ff7c6a06ac68c627d" in record, "the pinned commit is named")
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

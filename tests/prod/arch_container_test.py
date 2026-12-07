"""tests/prod/arch_container_test.py - a container is the whole engine, and nothing else.

Each of the four engines lives in its own directory with its own provenance record.  A
container carries no dependency snapshot: every file it builds is a file it owns or a
path the build resolves outside the container.  The four inert `deps/` snapshots and
their generator were removed on 2026-12-07; this test fails if either comes back, or if
an engine silently starts reading another engine's directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
ARCH_ROOT = DEV / "src/hyper/arch"
ARCHES = ("qwen35", "flint", "inkling2", "qwen4")
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")


def main() -> int:
    s = Suite("arch_container")

    for arch in ARCHES:
        folder = ARCH_ROOT / arch
        s.check(folder.is_dir(), f"{arch}: container directory exists")
        s.check((folder / "PROVENANCE.md").is_file(), f"{arch}: has a provenance record")

        # The snapshot and its generator stay gone.
        s.check(not (folder / "deps").exists(), f"{arch}: no deps/ snapshot")
        s.check(not (DEV / "tools/scaffold_deps.py").exists(), "tools/scaffold_deps.py is gone")

        # No engine includes a path into another engine's directory.
        for src in folder.rglob("*"):
            if not src.is_file() or src.suffix not in SOURCE_SUFFIXES:
                continue
            if "deps" in src.parts:
                continue
            text = src.read_text(encoding="utf-8", errors="replace")
            s.check("deps/" not in text, f"{arch}/{src.name}: no include into a deps/ snapshot")
            for other in ARCHES:
                if other == arch:
                    continue
                s.check(f"arch/{other}/" not in text,
                        f"{arch}/{src.name}: does not reach into arch/{other}/")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

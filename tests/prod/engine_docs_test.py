"""tests/prod/engine_docs_test.py - one doc set per engine, and every path it names is real.

Each engine is a sealed unit, so its folder is also its documentation: how it loads, what it
owns, what it may include, where its code came from, what is still open. A reader must be able
to answer those questions without leaving the folder.

The laws:
* the ten docs exist in every engine and README names each one;
* BUILD.txt lists files that exist;
* a path a doc names under this engine's folder exists (a doc naming a deleted file is a
  defect, and a stale path is how a reader learns the wrong layout);
* README, ARCHITECTURE and FILES do not name another engine's folder: a comparison belongs in
  PROVENANCE or ISOLATION, with its reason.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
ARCH = DEV / "src" / "hyper" / "arch"
ENGINES = ("qwen4", "qwen35", "inkling2", "flint")
DOCS = ("AGENTS.md", "ARCHITECTURE.md", "BENCH.md", "FILES.md", "GAP.md",
        "ISOLATION.md", "PROVENANCE.md", "README.md", "SUPPORT.md", "TODO.md")
# Docs allowed to name another engine: a provenance or isolation note says why.
COMPARISON_DOCS = {"PROVENANCE.md", "ISOLATION.md", "GAP.md", "TODO.md", "AGENTS.md"}
PATH = re.compile(r"src/hyper/arch/([a-z0-9]+)/([A-Za-z0-9_./-]+)")


def main() -> int:
    s = Suite("engine_docs")
    for engine in ENGINES:
        root = ARCH / engine
        s.check(root.is_dir(), f"{engine} folder exists")
        if not root.is_dir():
            continue
        missing = [d for d in DOCS if not (root / d).is_file()]
        s.check(not missing, f"{engine} has its ten docs" + ("" if not missing else f": {missing}"))

        readme = (root / "README.md").read_text(encoding="utf-8", errors="replace") if (root / "README.md").is_file() else ""
        unnamed = [d for d in DOCS if d != "README.md" and d not in readme]
        s.check(not unnamed, f"{engine} README names every doc" + ("" if not unnamed else f": {unnamed}"))

        build = root / "BUILD.txt"
        if build.is_file():
            absent = []
            for line in build.read_text(encoding="utf-8", errors="replace").splitlines():
                entry = line.split("#", 1)[0].strip()
                if entry and not (root / entry).is_file():
                    absent.append(entry)
            s.check(not absent, f"{engine} BUILD.txt lists real files" + ("" if not absent else f": {absent[:5]}"))

        stale = []
        foreign = []
        for doc in root.glob("*.md"):
            text = doc.read_text(encoding="utf-8", errors="replace")
            for owner, rel in PATH.findall(text):
                if not (ARCH / owner / rel).exists():
                    stale.append(f"{doc.name}: src/hyper/arch/{owner}/{rel}")
                elif owner != engine and doc.name not in COMPARISON_DOCS:
                    foreign.append(f"{doc.name}: names {owner}")
        s.check(not stale, f"{engine} docs name only existing paths" + ("" if not stale else f": {stale[:5]}"))
        s.check(not foreign, f"{engine} README/ARCHITECTURE/FILES name no other engine"
                             + ("" if not foreign else f": {foreign[:5]}"))
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

"""tests/prod/repo_hygiene_test.py - what must never reach a worktree.

A local path in a source file leaks a user's disk into the repository.  A binary blob does the
same to its size.  A test file that CMake never builds is dead code that looks like coverage, which
is worse than no test at all.  This is the check a precommit hook runs before anything else.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "packs", "data", "ref", "hyper-lab", "ggml"}
SKIP_PREFIX = ("build", "out", "cmake-build")
SOURCE = {".cpp", ".hpp", ".cu", ".cuh", ".h", ".py", ".ps1", ".sh", ".cmake", ".md", ".txt"}
SUITE_DIRS = ("gpu", "quality", "overload", "edge", "arch", "speed", "prod",
              "core", "kernels", "platform", "spec", "ngram", "artifact", "shell",
              "oracle", "engines")
# Manual diagnostics: a test-shaped file a person runs with a model and a card.  Its job is stated
# in its header, no lane can build it, and it is not a suite test, so registration does not apply.
MANUAL_DIRS = {"manual", "tools", "bench"}


def is_manual(rel: str) -> bool:
    parts = rel.split("/")
    return any(p in MANUAL_DIRS for p in parts[:-1])


def dynamic_registrations(cmake: str) -> set[str]:
    """Paths CMake builds through a variable: the engine test loops and the engine:path lists."""
    out: set[str] = set()
    arch_list = re.search(r"foreach\(_qeng([^)]*)\)", cmake)
    arches = arch_list.group(1).split() if arch_list else []
    for loop in re.finditer(r"foreach\((_[A-Za-z0-9_]+)([^)]*)\)", cmake):
        var, items = loop.group(1), loop.group(2).split()
        for item in items:
            for ext in (".cpp", ".cu"):
                if f"${{_qts}}/kernels/${{{var}}}{ext}" in cmake:
                    for arch in arches:
                        out.add(f"tests/engines/{arch}/kernels/{item}{ext}")
    for shared_path in re.finditer(r"tests/engines/\$\{_qeng\}/([^\"\s]+)", cmake):
        for arch in arches:
            out.add(f"tests/engines/{arch}/{shared_path.group(1)}")
    for pair in re.finditer(r'"(\w+):((?:tests/)?[^"]+_test\.(?:cpp|cu))"', cmake):
        engine, rel = pair.group(1), pair.group(2)
        if not rel.startswith("tests/"):
            out.add(f"tests/engines/{engine}/{rel}")
    return out
# The five files that predate this suite and are built by a loop the checker cannot see.
LEGACY_UNREGISTERED = {
    "tests/cuda/prefill_fused_iq_test.cpp",
    "tests/cuda/prefill_fused_moe_test.cpp",
    "tests/cuda/prefill_mmq_kquant_test.cpp",
    "tests/cuda/prefill_mmq_scatter_test.cpp",
    "tests/prefill/tuning_header_arch_family_test.cpp",
}


def walk() -> list[Path]:
    out = []
    for path in DEV.rglob("*"):
        if not path.is_file():
            continue
        parts = path.relative_to(DEV).parts
        if any(p in SKIP_DIRS or p.startswith(SKIP_PREFIX) for p in parts[:-1]):
            continue
        if path.name == "repo_hygiene_test.py":
            continue   # a scanner must not match its own needles
        if path.suffix.lower() in SOURCE or path.name == "CMakeLists.txt":
            out.append(path)
    return out


def main() -> int:
    s = Suite("repo_hygiene")
    files = walk()
    s.check(len(files) > 100, "the walk found the tree")
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8")

    for path in files:
        rel = path.relative_to(DEV).as_posix()
        raw = path.read_bytes()
        s.check(b"\x00" not in raw, f"{rel} is text, not a binary blob")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            s.check(False, f"{rel} is UTF-8")
            continue
        s.check("D:\\Developing" not in text, f"{rel} has no local project path")
        # A placeholder such as C:\Users\me teaches a user what to type. A real account
        # folder does not. Strip the two documented placeholders before the check.
        flat = text.replace("\\\\", "\\")
        for placeholder in ("C:\\Users\\me\\", "C:\\Users\\<user>\\"):
            flat = flat.replace(placeholder, "")
        s.check("C:\\Users" not in flat, f"{rel} has no user folder")
        # A source file never points at a model file or a build output on the author's disk.
        s.check("hyper.exe\\\"" not in text or "build\\hyper.exe --help" in text,
                f"{rel} quotes no built binary path")
        # A shipped file never points at a workspace-only folder (RAW/ or livetesting/), because
        # neither exists in a public checkout.  Scope: any path under a tests/ directory may cite
        # them in a fixture or a comment, and an engine's TODO.md is local and git-ignored, so both
        # are exempt; every other source, doc, launcher or tool file must stay clean.
        if "tests" not in rel.split("/") and path.name != "TODO.md":
            for needle in ("RAW/", "livetesting/"):
                s.check(needle not in text, f"{rel} points at no workspace-only {needle}")
        # Code never names its parent projects: the credit lives in the README Third parties
        # section, LICENSE and NOTICE, not in comments or strings (owner order 2026-12-10).
        # Functional identifiers (the --engine strata name, storage keys) are not scanned here;
        # this needle covers the project names as written in prose.
        if path.suffix.lower() not in (".md", ".txt") and path.name not in ("TODO.md", "PROVENANCE.md") \
                and "third_party" not in rel.split("/") and ".commandcode" not in rel.split("/"):
            lowered = text.lower()
            for needle in ("polystrata", "basalt"):
                s.check(needle not in lowered, f"{rel} names no parent project ({needle})")

    # Every compiled test in the new suite directories is registered, or it is dead code.
    suite_tests = sorted((DEV / "tests").glob("*/")) 
    for folder in suite_tests:
        if folder.name not in SUITE_DIRS:
            continue
        for test in folder.glob("*_test.cpp"):
            rel = test.relative_to(DEV).as_posix()
            s.check(rel in cmake, f"{rel} is registered in CMakeLists.txt")

    # The legacy five are still known, and the list has not grown.
    dynamic = dynamic_registrations(cmake)
    unregistered = {
        p.relative_to(DEV).as_posix()
        for p in (DEV / "tests").rglob("*_test.cpp")
        if p.relative_to(DEV).as_posix() not in cmake
        and p.relative_to(DEV).as_posix() not in dynamic
        and not is_manual(p.relative_to(DEV).as_posix())
    }
    s.eq(unregistered, LEGACY_UNREGISTERED, "the unregistered list is exactly the known legacy five")

    # A test file must be runnable: a Python test ends with the SystemExit stanza.
    for folder in suite_tests:
        if folder.name not in SUITE_DIRS:
            continue
        for test in folder.glob("*_test.py"):
            text = test.read_text(encoding="utf-8")
            s.has(text, "raise SystemExit", f"{test.name} exits with its own status")
            s.has(text, "suite import Suite", f"{test.name} uses the shared harness")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

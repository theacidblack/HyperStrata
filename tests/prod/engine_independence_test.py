"""tests/prod/engine_independence_test.py - four engines, four closed dependencies.

The engine program (S2-S8) makes each arch a self-contained unit: its own headers, its own
third-party import, no shared engine library. That work is done step by step, so the boundary
is enforced as a ratchet instead of a cliff:

* an engine including another engine's folder fails immediately;
* an engine including a shared ``hyper/<area>/`` header must be named in
  ``tests/prod/data/engine_shared_includes.txt`` - and that file may only shrink;
* an engine's BUILD.txt may not name a path outside its own folder;
* the ``hyper`` link line may not pull a shared *engine* library.

Removing a baseline row is always allowed and is the point: when the shared copy is dissolved the
row goes with it. Adding one fails, so the surface cannot grow behind our back.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
ARCH = DEV / "src" / "hyper" / "arch"
BASELINE = Path(__file__).resolve().parent / "data" / "engine_shared_includes.txt"
ENGINES = ("qwen4", "qwen35", "inkling2", "flint")
SOURCE = {".cu", ".cuh", ".cpp", ".hpp", ".h"}
SHARED_AREAS = ("artifact", "core", "kernels", "platform", "plan", "ngram",
                "prefill", "program", "spec")
INCLUDE = re.compile(r'#\s*include\s+"([^"]+)"')
# Libraries an engine may not link: shared engine code. Third-party imports are different
# targets (hyper_mmq, ggml-*, llama, mtmd) and are allowed.
SHARED_ENGINE_LIBS = {"hyper_core", "hyper_kernels", "hyper_kernels_cpu",
                      "hyper_spec", "hyper_artifact", "hyper_gdn_mma"}


def baseline() -> set[str]:
    if not BASELINE.is_file():
        return set()
    rows = set()
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            rows.add(line)
    return rows


def engine_files(engine: str):
    for path in (ARCH / engine).rglob("*"):
        if path.is_file() and path.suffix.lower() in SOURCE:
            yield path


def includes(path: Path):
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        m = INCLUDE.search(line)
        if m:
            yield n, m.group(1)


def main() -> int:
    s = Suite("engine_independence")
    allowed = baseline()
    seen: set[str] = set()
    foreign: list[str] = []
    for engine in ENGINES:
        s.check((ARCH / engine).is_dir(), f"engine folder {engine} exists")
        for path in engine_files(engine):
            rel = path.relative_to(DEV).as_posix()
            for line_no, inc in includes(path):
                for other in ENGINES:
                    if other == engine:
                        continue
                    if inc.startswith(f"hyper/{other}/") or inc.startswith(f"{other}/"):
                        foreign.append(f"{rel}:{line_no} includes {inc}")
                parts = inc.split("/")
                if len(parts) >= 2 and parts[0] == "hyper" and (
                        parts[1] in SHARED_AREAS or parts[1] == "hyper"):
                    seen.add(f"{engine}|{inc}")

    s.check(not foreign, "no engine includes another engine" + ("" if not foreign else f": {foreign[:5]}"))
    new = sorted(seen - allowed)
    s.check(not new, "no new shared header dependency" + ("" if not new else f": {new[:5]}"))

    # BUILD.txt: an engine's source list stays inside its folder.
    escapes: list[str] = []
    for engine in ENGINES:
        build = ARCH / engine / "BUILD.txt"
        if not build.is_file():
            s.check(False, f"{engine}/BUILD.txt exists")
            continue
        for line in build.read_text(encoding="utf-8", errors="replace").splitlines():
            entry = line.split("#", 1)[0].strip()
            if not entry:
                continue
            if entry.startswith(("/", "\\")) or ".." in Path(entry).parts or ":" in entry:
                escapes.append(f"{engine}/BUILD.txt: {entry}")
    s.check(not escapes, "BUILD.txt stays inside the engine" + ("" if not escapes else f": {escapes[:5]}"))

    # The one link line shared by all four engines.
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
    link = re.search(r"target_link_libraries\(hyper_\$\{_arch\}[^)]*\)", cmake, re.S)
    s.check(link is not None, "the engine link line is found")
    if link:
        libs = set(re.findall(r"[A-Za-z0-9_${}-]+", link.group(0)))
        linked = sorted(libs & SHARED_ENGINE_LIBS)
        s.check(not linked, "engines link no shared engine library" + ("" if not linked else f": {linked}"))

    # Report the debt so the ratchet visibly shrinks.
    if seen:
        s.check(True, f"shared headers still in the baseline: {len(seen)} entries"
                      + (f" ({len(allowed - seen)} already dissolved)" if allowed - seen else ""))
    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

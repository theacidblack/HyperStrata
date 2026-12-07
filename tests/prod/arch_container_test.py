"""tests/prod/arch_container_test.py - a container is the whole engine, and nothing else.

Each of the four engines lives in its own directory with its own provenance record.  A
container carries no dependency snapshot: every file it builds is a file it owns or a
path the build resolves outside the container.  The four inert `deps/` snapshots and
their generator were removed on 2026-12-07; this test fails if either comes back, or if
an engine silently starts reading another engine's directory.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
ARCH_ROOT = DEV / "src/hyper/arch"
ARCHES = ("qwen35", "flint", "inkling2", "qwen4")
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")

# Sources every engine must compile for itself.  Qwen3.6 adds fattn.cu.
OWNED_SOURCES = (
    "kernels.cu", "fwht.cu", "mmq.cu", "mmq_nvfp4.cu", "mmq_nvfp4_halves.cu",
    "native_mmvq.cu", "device.cu", "gpu_lane.cpp", "memory.cpp",
    "draft_policy.cpp", "suffix_drafter.cpp",
)

# GDN is Qwen4's own mechanism.  Qwen3.6 and Flint still carry the group because their
# kernels.cu includes it under HYPER_GDN_MMA; Inkling 2 never called gdn_mma_step and
# dropped the five files on 2026-12-07.  This list keeps that fact checked both ways.
GDN_OWNERS = ("qwen35", "flint", "qwen4")

# The container skeleton.  Every engine uses these names; a module that means the
# same thing is spelled the same way in all four, and a new arch copies the same
# tree.  Engine-specific subsystems are named after themselves, never a synonym.
CORE_MODULES = ("runtime", "model", "kernels", "platform",
                "artifact", "core", "spec", "shell")
STANDARD_MODULES = ("experts", "cache", "drafter", "vision")
EXTRA_MODULES = {
    "qwen35": ("attention",),
    "flint": (),
    "inkling2": (),   # Inkling 2's attention lives in model/inkling2.cu
    "qwen4": ("attention", "hyper_connections", "ple", "gdn"),
}
ROOT_DOCS = (
    "AGENTS.md", "ARCHITECTURE.md", "BENCH.md", "FILES.md", "GAP.md",
    "ISOLATION.md", "PROVENANCE.md", "README.md",
)

# Shared libraries the engine binary must not link.
RETIRED_LIBS = ("hyper_engine", "hyper_kernels", "hyper_spec")


def main() -> int:
    s = Suite("arch_container")

    for arch in ARCHES:
        folder = ARCH_ROOT / arch
        s.check(folder.is_dir(), f"{arch}: container directory exists")
        s.check((folder / "PROVENANCE.md").is_file(), f"{arch}: has a provenance record")

        # The skeleton: same module names in all four engines, one root source.
        s.check((folder / f"{arch}.hpp").is_file(), f"{arch}: unit header at the root")
        for doc in ROOT_DOCS:
            s.check((folder / doc).is_file(), f"{arch}: has {doc}")
        for module in CORE_MODULES:
            s.check((folder / module).is_dir(), f"{arch}: has {module}/")
            s.check(any(p.is_file() for p in (folder / module).rglob("*")),
                    f"{arch}: {module}/ holds files")
        s.check((folder / "runtime/engine.hpp").is_file(), f"{arch}: runtime/engine.hpp")
        allowed = set(CORE_MODULES) | set(STANDARD_MODULES) | set(EXTRA_MODULES[arch])
        for child in folder.iterdir():
            if child.is_dir():
                s.check(child.name in allowed, f"{arch}: {child.name}/ is a skeleton module")
        for child in folder.iterdir():
            if child.is_file() and child.suffix in SOURCE_SUFFIXES:
                s.check(child.name == f"{arch}.hpp",
                        f"{arch}: only the unit header is a root source ({child.name})")

        # Its tests are its own, and they live in the test realm, not in the container.
        realm = DEV / "tests" / "engines" / arch
        s.check(realm.is_dir(), f"{arch}: has a test realm under tests/engines/")
        if realm.is_dir():
            s.check(any(p.is_file() for p in realm.rglob("*")), f"{arch}: the test realm holds files")

        # The snapshot and its generator stay gone.
        s.check(not (folder / "deps").exists(), f"{arch}: no deps/ snapshot")
        s.check(not (DEV / "tools/scaffold_deps.py").exists(), "tools/scaffold_deps.py is gone")

        # The engine owns the implementation it compiles, wherever its modules put it.
        for name in OWNED_SOURCES:
            s.check(any(folder.rglob(name)), f"{arch}: carries {name}")

        # A group an engine does not call is absent, not carried for decoration.
        s.check(any(folder.rglob("gdn_mma.cu")) == (arch in GDN_OWNERS),
                f"{arch}: gdn_mma.cu is present exactly when this engine calls it")

        # The engine owns the implementation it compiles, and declares it in its own
        # BUILD.txt; the shared wrapper generator reads that file and nothing else.
        manifest = folder / "BUILD.txt"
        s.check(manifest.is_file(), f"{arch}: has a BUILD.txt source list")
        if manifest.is_file():
            listed = [line.split("#", 1)[0].strip()
                      for line in manifest.read_text(encoding="utf-8").splitlines()]
            listed = [line for line in listed if line]
            s.check(bool(listed), f"{arch}: BUILD.txt lists sources")
            for rel in listed:
                s.check((folder / rel).is_file(), f"{arch}: BUILD.txt names an existing file: {rel}")
                s.check(not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                        f"{arch}: BUILD.txt path stays inside the container: {rel}")
                s.check(Path(rel).suffix in (".cpp", ".cu"),
                        f"{arch}: BUILD.txt lists only engine sources: {rel}")
                s.check("_test" not in Path(rel).stem and "bench" not in Path(rel).stem,
                        f"{arch}: BUILD.txt does not list a test or bench: {rel}")
            wrappers = {p.name for p in (DEV / "src/hyper/shell/gen" / arch).glob("w_*")}
            expected = {f"w_{Path(rel).stem}{Path(rel).suffix}" for rel in listed}
            s.check(wrappers == expected,
                    f"{arch}: generated wrappers match BUILD.txt ({len(wrappers)} vs {len(expected)})")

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

    # The binary links the engines and third-party code, not a shared engine library.
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8")
    hyper_link = cmake.split("target_link_libraries(hyper PRIVATE", 1)[1].split(")", 1)[0]
    for lib in RETIRED_LIBS:
        s.check(lib not in hyper_link, f"hyper does not link {lib}")
    s.check(not re.search(r"add_(?:library|executable)\(\s*hyper_engine\b", cmake),
            "hyper_engine is not defined")

    # No engine header is global any more.
    prelude = (DEV / "src/hyper/shell/prelude.hpp").read_text(encoding="utf-8")
    for header in ("hyper/hyper/kernels.hpp", "hyper/hyper/fwht.hpp", "../mmq.hpp"):
        s.check(header not in prelude, f"prelude does not pin {header}")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

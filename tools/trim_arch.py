#!/usr/bin/env python3
"""trim_arch.py - drop the other arches' files from one arch container.

The four containers under `src/hyper/arch/<arch>/` were seeded with a full copy of
the flat engine tree. A container should hold its own arch's code plus the shared
engine code, not the other three arches. This tool deletes exactly the files whose
name belongs to another arch:

    qwen35   -> qwen35*, q35_*
    flint    -> flint*
    inkling2 -> inkling2*, ink_*
    qwen4    -> qwen4*

Engine files with no arch prefix (kernels.cu, engine.cpp, ...) and this arch's own
files are never touched. It prints every path; nothing is deleted without --apply.

    python tools/trim_arch.py --arch qwen4 --dry-run
    python tools/trim_arch.py --arch qwen4 --apply
    python tools/trim_arch.py --arch qwen4 --verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ARCHES = ("qwen35", "flint", "inkling2", "qwen4")
PREFIXES = {
    "qwen35": ("qwen35", "q35_"),
    "flint": ("flint",),
    "inkling2": ("inkling2", "ink_"),
    "qwen4": ("qwen4",),
}


def foreign(arch: str, name: str) -> bool:
    return any(name.startswith(p) for other, ps in PREFIXES.items() if other != arch for p in ps)


def targets(folder: Path, arch: str) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and foreign(arch, p.name))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=ARCHES, required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    folder = Path(__file__).resolve().parents[1] / "src" / "hyper" / "arch" / args.arch
    if not folder.is_dir():
        raise SystemExit(f"missing folder: {folder}")
    found = targets(folder, args.arch)
    if args.verify:
        print(f"{args.arch}: {'OK' if not found else 'FAIL'} foreign_files={len(found)}")
        for p in found[:20]:
            print(f"  foreign: {p.name}")
        return 0 if not found else 1
    if not found:
        print(f"{args.arch}: nothing to trim")
        return 0
    for p in found:
        print(f"{'delete' if args.apply else 'would delete'} {p.relative_to(folder.parents[2])}")
        if args.apply:
            p.unlink()
    print(f"{args.arch}: {'deleted' if args.apply else 'would delete'} {len(found)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

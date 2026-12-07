#!/usr/bin/env python3
"""scaffold_arch.py - copy the flat engine tree into one arch folder.

The owner order is four self-contained engine folders. This tool does the copy step
only: every code file in src/hyper is copied byte for byte into
src/hyper/arch/<arch>/. It never edits, never deletes and never overwrites a file that
already exists with different content.

    python tools/scaffold_arch.py --dry-run
    python tools/scaffold_arch.py --arch qwen4 --apply
    python tools/scaffold_arch.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ARCHES = ("qwen35", "flint", "inkling2", "qwen4")
CODE_SUFFIXES = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_files(src: Path) -> list[Path]:
    return sorted(p for p in src.iterdir() if p.is_file() and p.suffix in CODE_SUFFIXES)


def dest_dir(src: Path, arch: str) -> Path:
    if arch not in ARCHES:
        raise SystemExit(f"unknown arch {arch!r}; choose from {', '.join(ARCHES)}")
    return src / "arch" / arch


def dry_run(src: Path) -> int:
    files = source_files(src)
    total = sum(p.stat().st_size for p in files)
    print(f"source files: {len(files)}")
    print(f"source bytes: {total}")
    for arch in ARCHES:
        d = dest_dir(src, arch)
        existing = sorted(p.name for p in d.iterdir() if p.suffix in CODE_SUFFIXES) if d.is_dir() else []
        print(f"{arch}: dest_exists={d.is_dir()} code_files_there={len(existing)}")
    return 0


def apply_one(src: Path, arch: str) -> int:
    files = source_files(src)
    d = dest_dir(src, arch)
    if not d.is_dir():
        raise SystemExit(f"missing arch folder: {d}")
    copied = 0
    same = 0
    conflicts = []
    for p in files:
        target = d / p.name
        if target.exists():
            if sha256(target) == sha256(p):
                same += 1
                continue
            conflicts.append(p.name)
            continue
        shutil.copy2(p, target)
        copied += 1
    print(f"{arch}: copied={copied} already_same={same} conflicts={len(conflicts)}")
    for name in conflicts:
        print(f"  conflict: {name} exists with different content; not overwritten")
    return 1 if conflicts else 0


def verify_one(src: Path, arch: str) -> int:
    files = source_files(src)
    d = dest_dir(src, arch)
    if not d.is_dir():
        print(f"{arch}: FAIL missing folder {d}")
        return 1
    missing = []
    different = []
    for p in files:
        target = d / p.name
        if not target.is_file():
            missing.append(p.name)
        elif sha256(target) != sha256(p):
            different.append(p.name)
    names = {p.name for p in files}
    extra = sorted(p.name for p in d.iterdir()
                   if p.is_file() and p.suffix in CODE_SUFFIXES and p.name not in names)
    ok = not missing and not different and not extra
    print(f"{arch}: {'OK' if ok else 'FAIL'} source={len(files)} "
          f"missing={len(missing)} different={len(different)} extra={len(extra)}")
    for name in missing[:10]:
        print(f"  missing: {name}")
    for name in different[:10]:
        print(f"  different: {name}")
    for name in extra[:10]:
        print(f"  extra: {name}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=ARCHES)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    src = Path(__file__).resolve().parents[1] / "src" / "hyper"
    if not src.is_dir():
        raise SystemExit(f"missing source dir: {src}")
    if args.verify:
        rc = 0
        for arch in ([args.arch] if args.arch else ARCHES):
            rc |= verify_one(src, arch)
        return rc
    if args.apply:
        if not args.arch:
            raise SystemExit("--apply needs --arch <name>")
        return apply_one(src, args.arch)
    return dry_run(src)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

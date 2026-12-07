#!/usr/bin/env python3
"""scaffold_deps.py - give one arch folder its own copy of the shared primitives.

The owner order is four folders that are almost their own repository. The engine
sources already live in src/hyper/arch/<arch>/. This tool copies the primitives the
engine links against into <arch>/deps/, byte for byte, so the folder references nothing
outside itself except the pinned llama.cpp checkout (ggml) and the CUDA toolkit.

    python tools/scaffold_deps.py --arch qwen4 --apply
    python tools/scaffold_deps.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ARCHES = ("qwen35", "flint", "inkling2", "qwen4")
DEPS = ("src/kernels", "src/platform", "src/core", "src/spec", "src/prefill", "src/ngram", "include")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            yield p


def apply_one(dev: Path, arch: str) -> int:
    dest_root = dev / "src" / "hyper" / "arch" / arch / "deps"
    copied = same = 0
    conflicts: list[str] = []
    for rel in DEPS:
        src = dev / rel
        if not src.is_dir():
            raise SystemExit(f"missing source dep: {src}")
        for p in iter_files(src):
            relpath = p.relative_to(dev)
            target = dest_root / relpath
            if target.exists():
                if sha256(target) == sha256(p):
                    same += 1
                    continue
                conflicts.append(str(relpath))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            copied += 1
    print(f"{arch}: deps copied={copied} already_same={same} conflicts={len(conflicts)}")
    for c in conflicts[:20]:
        print(f"  conflict: {c}")
    return 1 if conflicts else 0


def verify_one(dev: Path, arch: str) -> int:
    dest_root = dev / "src" / "hyper" / "arch" / arch / "deps"
    missing = different = 0
    total = 0
    for rel in DEPS:
        for p in iter_files(dev / rel):
            total += 1
            target = dest_root / p.relative_to(dev)
            if not target.is_file():
                missing += 1
            elif sha256(target) != sha256(p):
                different += 1
    ok = missing == 0 and different == 0
    print(f"{arch}: deps {'OK' if ok else 'FAIL'} source={total} "
          f"missing={missing} different={different}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", choices=ARCHES)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    dev = Path(__file__).resolve().parents[1]
    if args.verify:
        rc = 0
        for arch in ([args.arch] if args.arch else ARCHES):
            rc |= verify_one(dev, arch)
        return rc
    if args.apply:
        if not args.arch:
            raise SystemExit("--apply needs --arch <name>")
        return apply_one(dev, args.arch)
    print("nothing to do: pass --apply --arch <name> or --verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

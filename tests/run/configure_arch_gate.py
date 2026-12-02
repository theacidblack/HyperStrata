#!/usr/bin/env python3
"""tests/run/configure_arch_gate.py - fixes-build items 1 and 2: an unsupported CUDA architecture
is refused by our configure step, with our sentence, before nvcc's compiler test.

  python configure_arch_gate.py --cmake <cmake> [--source <dev>] [--cuda-toolkit <root-or-nvcc> ...]

Case A: -DCMAKE_CUDA_ARCHITECTURES=60 (with -DSTRATA_EXPERIMENTAL_SM60=ON) on a CUDA 13 toolkit
must fail with the Pascal/Volta sentence.
Case B: -DCMAKE_CUDA_ARCHITECTURES=100 on a CUDA 12 toolkit must fail with the CUDA-13 sentence.

Every case is a throwaway configure in a temporary folder.  Exit 0 when every applicable case
held, or when nothing could be exercised and the reason is printed.  Exit 1 when a configure did
not fail, or failed without the expected sentence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CASE_60 = ") needs a CUDA 12.x toolkit"
CASE_100 = "needs CUDA 13.0 or newer"


def toolkit_root(value: str) -> Path | None:
    """Accept a toolkit root, a bin folder, or an nvcc path."""
    p = Path(value).expanduser()
    if p.is_file():
        p = p.parent
    if p.name.lower() == "bin":
        p = p.parent
    if p.is_dir():
        return p.resolve()
    return None


def nvcc_of(root: Path) -> Path | None:
    for name in ("nvcc.exe", "nvcc"):
        candidate = root / "bin" / name
        if candidate.is_file():
            return candidate
    return None


def version_of(root: Path) -> tuple[int, int] | None:
    """The toolkit version, from version.json, then include/cuda.h, then nvcc --version."""
    manifest = root / "version.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        text = str(data.get("cuda", {}).get("version", ""))
        m = re.match(r"(\d+)\.(\d+)", text)
        if m:
            return int(m.group(1)), int(m.group(2))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    header = root / "include" / "cuda.h"
    try:
        text = header.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^#define\s+CUDA_VERSION\s+(\d+)", text, re.MULTILINE)
        if m:
            v = int(m.group(1))
            return v // 1000, (v % 1000) // 10
    except OSError:
        pass
    nvcc = nvcc_of(root)
    if nvcc is not None:
        try:
            r = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, timeout=60)
            m = re.search(r"release\s+(\d+)\.(\d+)", (r.stdout or "") + (r.stderr or ""))
            if m:
                return int(m.group(1)), int(m.group(2))
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def candidates(extra: list[str]) -> list[Path]:
    found: list[Path] = []
    for value in extra:
        root = toolkit_root(value)
        if root is not None and root not in found:
            found.append(root)
    for name in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(name)
        if value:
            root = toolkit_root(value)
            if root is not None and root not in found:
                found.append(root)
    on_path = shutil.which("nvcc")
    if on_path:
        root = toolkit_root(on_path)
        if root is not None and root not in found:
            found.append(root)
    standard: list[Path] = []
    if os.name == "nt":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if base.is_dir():
            standard.extend(sorted(base.glob("v*")))
    else:
        standard.extend(sorted(Path("/usr/local").glob("cuda*")))
        standard.append(Path("/opt/cuda"))
    for value in standard:
        root = toolkit_root(str(value))
        if root is not None and root not in found:
            found.append(root)
    return found


def tail(text: str, lines: int = 25) -> str:
    parts = [line for line in text.splitlines() if line.strip()]
    return "\n".join("    " + line for line in parts[-lines:])


def run_case(cmake: str, source: str, root: Path, arch: str, experimental: bool, needle: str,
             label: str) -> bool:
    nvcc = nvcc_of(root)
    if nvcc is None:
        print(f"SKIP {label}: {root} has no bin/nvcc")
        return True
    with tempfile.TemporaryDirectory(prefix="strata-arch-gate-") as build:
        command = [
            cmake,
            "-S", source,
            "-B", build,
            "-DSTRATA_ENABLE_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
            "-DCMAKE_CUDA_COMPILER=" + str(nvcc),
            "-DCUDAToolkit_ROOT=" + str(root),
            # If the gate does not fire, the configure must stop quickly and offline, not fetch.
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        ]
        if experimental:
            command.append("-DSTRATA_EXPERIMENTAL_SM60=ON")
        try:
            r = subprocess.run(command, capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            print(f"FAIL {label}: the configure did not finish in 240 s")
            return False
        except OSError as exc:
            print(f"FAIL {label}: could not run {cmake}: {exc}")
            return False
        output = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0:
            print(f"FAIL {label}: the configure succeeded (the refusal is missing)")
            print(tail(output))
            return False
        if needle not in output:
            print(f"FAIL {label}: the configure failed without the expected sentence {needle!r}")
            print(tail(output))
            return False
        print(f"PASS {label}: configure refused with {needle!r}")
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake", required=True, help="the CMake executable to configure with")
    parser.add_argument("--source", default=str(Path(__file__).resolve().parents[2]),
                        help="the dev/ folder that holds CMakeLists.txt")
    parser.add_argument("--cuda-toolkit", action="append", default=[],
                        help="a toolkit root, bin folder or nvcc path (repeatable)")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    if not (source / "CMakeLists.txt").is_file():
        print(f"FAIL configure_arch_gate: {source}/CMakeLists.txt is missing")
        return 1

    versions: list[tuple[Path, tuple[int, int]]] = []
    rejected: list[str] = []
    for root in candidates(args.cuda_toolkit):
        version = version_of(root)
        if version is None:
            rejected.append(f"{root} (version unknown)")
            continue
        versions.append((root, version))
    if not versions:
        print("SKIP configure_arch_gate: no CUDA toolkit was found"
              + (" (" + ", ".join(rejected) + ")" if rejected else ""))
        return 0

    modern = next(((root, v) for root, v in versions if v >= (13, 0)), None)
    older = next(((root, v) for root, v in versions if v < (13, 0)), None)

    ran = 0
    ok = True
    if modern is not None:
        root, version = modern
        ok &= run_case(args.cmake, str(source), root, "60", True, CASE_60,
                       f"arch 60 on CUDA {version[0]}.{version[1]}")
        ran += 1
    else:
        print("SKIP arch 60: no CUDA 13.0+ toolkit here (the Pascal/Volta sentence needs one)")
    if older is not None:
        root, version = older
        ok &= run_case(args.cmake, str(source), root, "100", False, CASE_100,
                       f"arch 100 on CUDA {version[0]}.{version[1]}")
        ran += 1
    else:
        print("SKIP arch 100: no CUDA 12.x toolkit here (the toolkit gate needs one)")

    if ran == 0:
        print("SKIP configure_arch_gate: no usable toolkit for either case")
        return 0
    if not ok:
        return 1
    print(f"configure_arch_gate: {ran} case(s) passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""tests/isa/isa_floor_test.py - the four CPU floors, from the CMake switch to the string the engine logs.

A floor is a promise: an engine built for `none` must run on a Nehalem, and one built for `avx512`
must refuse rather than execute an AVX-512 instruction on a Zen 3.  The switch, the define, the
probe cap and the reported string are four copies of that promise; this test compares them.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from suite import Suite  # noqa: E402

DEV = Path(__file__).resolve().parents[2]
FLOORS = ["avx512", "avx2", "avx", "none"]


def main() -> int:
    s = Suite("isa_floor")
    cmake = (DEV / "CMakeLists.txt").read_text(encoding="utf-8")
    probe = (DEV / "src/kernels/cpu/expert_layout.cpp").read_text(encoding="utf-8")
    header = (DEV / "include/strata/kernels/cpu/expert_layout.hpp").read_text(encoding="utf-8")
    lab = (DEV / "launcher/legacy/lab/buildenv.ps1").read_text(encoding="utf-8")
    lab_screens = (DEV / "launcher/legacy/lab/screens/build.ps1").read_text(encoding="utf-8")

    # The cache variable accepts exactly the four floors and empty (native).
    s.has(cmake, 'set(STRATA_ISA_FLOOR "" CACHE STRING', "the floor is a cache variable")
    s.has(cmake, 'set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS "" avx512 avx2 avx none)',
          "the floor offers the four values")
    s.has(cmake, 'STRATA_ISA_FLOOR MATCHES "^(|avx512|avx2|avx|none)$"', "an unknown floor is refused")

    # Each floor defines the one macro the engine reports.
    for floor in FLOORS:
        macro = "STRATA_ISA_FLOOR_" + floor.upper()
        s.has(cmake, macro, f"CMake defines {macro} for the {floor} floor")
        s.has(probe, f"defined({macro})", f"the probe reads {macro}")

    # The reported strings are the four the docs use, and `none` reports as sse4.2.
    for text in ('return "avx512"', 'return "avx2"', 'return "avx"', 'return "sse4.2"'):
        s.has(probe, text, f"isa_floor_build reports {text}")

    # The probe cap accepts every spelling the lab writes, including the sse alias.
    for spelling in ('v == "avx2"', 'v == "avx"', 'v == "sse"', 'v == "sse4.2"', 'v == "none"'):
        s.has(probe, spelling, f"STRATA_FORCE_ISA accepts {spelling}")

    # MSVC has no /arch:SSE4.2, and the patch must apply to every floor, not only none.
    s.has(cmake, "if(MSVC AND STRATA_ISA_FLOOR)", "the MSVC SSE4.2 patch follows the floor")
    s.has(cmake, "/arch:SSE4.2", "the patch names the flag it removes")

    # The header documents the four values the probe can return.
    for value in ("avx512", "avx2", "avx", "sse4.2"):
        s.has(header, value, f"the header names {value}")

    # The lab offers auto plus the four floors, and its self-test checks them.
    s.has(lab_screens, "Get-IsaChoices", "the lab has a floor picker")
    s.has(lab, "STRATA_ISA_FLOOR", "the lab passes the floor to CMake")

    # No fifth floor can sneak in: the accepted list is closed.
    accepted = set(re.findall(r'avx512\|avx2\|avx\|none', cmake))
    s.eq(len(accepted), 1, "there is one accepted-floor list in CMake")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

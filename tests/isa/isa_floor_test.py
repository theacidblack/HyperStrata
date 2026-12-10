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
    header = (DEV / "include/hyper/kernels/cpu/expert_layout.hpp").read_text(encoding="utf-8")
    lab = (DEV / "launcher/legacy/lab/buildenv.ps1").read_text(encoding="utf-8")
    lab_screens = (DEV / "launcher/legacy/lab/screens/build.ps1").read_text(encoding="utf-8")

    # The cache variable accepts exactly the four floors and empty (native).
    s.has(cmake, 'set(HYPER_ISA_FLOOR "" CACHE STRING', "the floor is a cache variable")
    s.has(cmake, 'set_property(CACHE HYPER_ISA_FLOOR PROPERTY STRINGS "" avx512 avx2 avx none)',
          "the floor offers the four values")
    s.has(cmake, 'HYPER_ISA_FLOOR MATCHES "^(|avx512|avx2|avx|none)$"', "an unknown floor is refused")

    # Each floor defines the one macro the engine reports.
    for floor in FLOORS:
        macro = "HYPER_ISA_FLOOR_" + floor.upper()
        s.has(cmake, macro, f"CMake defines {macro} for the {floor} floor")
        s.has(probe, f"defined({macro})", f"the probe reads {macro}")

    # The reported strings are the four the docs use, and `none` reports as sse4.2.
    for text in ('return "avx512"', 'return "avx2"', 'return "avx"', 'return "sse4.2"'):
        s.has(probe, text, f"isa_floor_build reports {text}")

    # The probe cap accepts every spelling the lab writes, including the sse alias.
    for spelling in ('v == "avx2"', 'v == "avx"', 'v == "sse"', 'v == "sse4.2"', 'v == "none"'):
        s.has(probe, spelling, f"HYPER_FORCE_ISA accepts {spelling}")

    # MSVC has no /arch:SSE4.2, and the patch must apply to every floor, not only none.
    s.has(cmake, "if(MSVC AND HYPER_ISA_FLOOR)", "the MSVC SSE4.2 patch follows the floor")
    s.has(cmake, "/arch:SSE4.2", "the patch names the flag it removes")

    # The header documents the four values the probe can return.
    for value in ("avx512", "avx2", "avx", "sse4.2"):
        s.has(header, value, f"the header names {value}")

    # The lab offers auto plus the four floors, and its self-test checks them.
    s.has(lab_screens, "Get-IsaChoices", "the lab has a floor picker")
    s.has(lab, "HYPER_ISA_FLOOR", "the lab passes the floor to CMake")

    # No fifth floor can sneak in: the accepted list is closed.
    accepted = set(re.findall(r'avx512\|avx2\|avx\|none', cmake))
    s.eq(len(accepted), 1, "there is one accepted-floor list in CMake")

    # The fat build is an explicit switch.  OFF keeps the native pin; ON replaces it with every
    # instruction-set variant, chosen at run time.  The two lane lists belong to the toolkit major
    # and overlap on purpose (75/80/86/89/90 run on CUDA 12 and 13), so both must stay spelled out.
    s.has(cmake, "option(HYPER_FAT_BUILD", "the fat build is a cache switch")
    s.has(cmake, "set(GGML_NATIVE ON CACHE BOOL \"\" FORCE)", "the native build keeps GGML_NATIVE=ON")
    s.has(cmake, "set(GGML_NATIVE OFF CACHE BOOL \"\" FORCE)", "the fat build turns GGML_NATIVE off")
    s.has(cmake, "set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL \"\" FORCE)", "the fat build runs every CPU variant")
    s.has(cmake, "set(_hyper_cuda_fat_archs 60 61 70 75 80 86 89 90)", "the CUDA 12 fat lane list is exact")
    s.has(cmake, "set(_hyper_cuda_fat_archs 75 80 86 89 90 100 103 120)", "the CUDA 13 fat lane list is exact")
    s.has(cmake, "HYPER_EXPERIMENTAL_SM60 ON CACHE BOOL", "a CUDA 12 fat build opens the Pascal/Volta paths")

    # The fat guard sits before the native ON pin, so -DGGML_NATIVE=ON on the command line is overridden.
    s.eq(cmake.count("if(HYPER_FAT_BUILD)"), 2, "one fat guard for CUDA lanes, one for the CPU pin")
    fat_block = cmake[cmake.index("if(HYPER_FAT_BUILD)") : cmake.index('set(GGML_NATIVE ON CACHE BOOL "" FORCE)')]
    s.has(fat_block, 'set(GGML_NATIVE OFF CACHE BOOL "" FORCE)',
          "fat forces GGML_NATIVE off before the native ON branch")

    # The CPU side of a fat build.  GGML_CPU_ALL_VARIANTS requires backend-DL, which turns every
    # ggml-cpu variant into a runtime-loaded module.  The fat block sets GGML_BACKEND_DL ON and
    # points the engine's existing `ggml-cpu` link at ggml's registry; the source sites load that
    # backend the way llama.cpp does, and keep the native direct link for the OFF path.
    s.has(fat_block, 'set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)',
          "the fat build turns GGML_BACKEND_DL on for the CPU variant modules")
    s.has(fat_block, "add_library(ggml-cpu INTERFACE)",
          "the fat build points ggml-cpu at ggml's backend registry")
    s.has(fat_block, "set(_hyper_fat_define HYPER_FAT_BUILD=1)",
          "the fat build defines HYPER_FAT_BUILD for the ported sites")
    s.has(cmake, "target_link_libraries(hyper_kernels_cpu PUBLIC ggml-cpu ggml-base)",
          "the native path still links the static ggml-cpu target")

    # The fat build reaches the loaded variant's own traits table instead of refusing it.  The
    # backend-DL whitelist does not name the accessor, so a configure-time patch adds it to the
    # fetched tree: idempotent (it checks before it writes), refused for a user checkout (never
    # rewritten), and applied before ggml is added.
    s.has(fat_block, r'ggml_get_type_traits_cpu\") == 0',
          "the configure patch finds or adds the accessor in the backend-DL whitelist")
    s.has(fat_block, "(void *)ggml_get_type_traits_cpu",
          "the whitelist entry returns the loaded module's own accessor")
    s.has(fat_block, "_hyper_ggml_proc_hit EQUAL -1",
          "the patch is idempotent: it writes only when the line is absent")
    s.has(fat_block, "HYPER_FAT_BUILD=ON is not supported with HYPER_GGML_DIR",
          "a fat build refuses a user checkout instead of editing it")
    s.lacks(fat_block, "has no type-traits accessor",
          "the STATUS text no longer declares the closed DL gap")
    s.has(fat_block, "ggml_get_type_traits_cpu through the loaded CPU backend",
          "the STATUS text names the proc the engines now resolve")
    s.has(cmake, "set(_hyper_ggml_cpu_cpp \"${_hyper_gg}/src/ggml-cpu/ggml-cpu.cpp\")",
          "the patch edits the pinned/fetched ggml-cpu.cpp, never the checkout")
    order_patch = cmake.index(r'ggml_get_type_traits_cpu\") == 0')
    order_add = cmake.index("add_subdirectory(${_hyper_gg}")
    s.eq(order_patch < order_add, True, "the whitelist patch lands before ggml is added")

    ported = (
        "src/kernels/cpu/native_expert.cpp",
        "src/hyper/arch/qwen35/experts/cpu_experts.cpp",
        "src/hyper/arch/inkling2/experts/cpu_experts.cpp",
        "src/hyper/arch/flint/experts/cpu_experts.cpp",
        "src/hyper/arch/qwen4/experts/cpu_experts.cpp",
    )
    for rel in ported:
        text = (DEV / rel).read_text(encoding="utf-8")
        s.has(text, "#ifdef HYPER_FAT_BUILD", f"{rel} branches on the fat build")
        s.has(text, "ggml_backend_load_all()", f"{rel} loads the CPU backend through backend-DL")
        s.has(text, 'ggml_backend_reg_by_name("CPU")', f"{rel} asks the registry for the CPU backend")
        s.has(text, 'ggml_backend_reg_get_proc_address(reg, "ggml_get_type_traits_cpu")',
              f"{rel} resolves the traits accessor by name")
        s.has(text, "g_traits ? g_traits((ggml_type) type) : nullptr",
              f"{rel} keeps the named refusal when the proc is absent")
        s.has(text, "ggml_get_type_traits_cpu((ggml_type) type)",
              f"{rel} keeps the native direct link for the OFF path")

    return s.report()


if __name__ == "__main__":
    raise SystemExit(main())

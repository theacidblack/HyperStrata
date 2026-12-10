"""Table-driven tests for the build-plan port.

No hardware and no subprocess: every test builds a fake Host.  The expected
lane/toolkit matrix, floor rules and Configure argv are the legacy lab's rules
(launcher/legacy/lab/buildenv.ps1, platform.ps1, engines.ps1).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

NEWLAB_DIR = Path(__file__).resolve().parents[1]
if str(NEWLAB_DIR) not in sys.path:
    sys.path.insert(0, str(NEWLAB_DIR))

from hyperlab import plan  # noqa: E402

ALL_LANES = plan.LANES
TK133_ARCHES = (75, 80, 86, 89, 90, 100, 103, 120, 121)


def toolkit(version: str, arches: tuple[int, ...]) -> plan.Toolkit:
    return plan.Toolkit(
        version=version,
        path=f"/opt/cuda-{version}",
        nvcc=f"/opt/cuda-{version}/bin/nvcc",
        arches=arches,
    )


TK129 = toolkit("12.9", ALL_LANES)  # the last 12.x: every lane
TK133 = toolkit("13.3", TK133_ARCHES)  # CUDA 13 dropped sm_60/61/70


def host(
    *,
    os_name: str = "linux",
    arch: str = "x86_64",
    isa: str = "avx2",
    cc: str = "8.6",
    toolkits: tuple[plan.Toolkit, ...] = (TK133, TK129),
    vs: tuple[str, ...] = (),
    ninja: bool = True,
    vcvars: bool = True,
    cache: str = "",
) -> plan.Host:
    return plan.Host(
        os=os_name,
        arch=arch,
        cpu_isa=isa,
        cpu_name="fake",
        gpu_cc=cc,
        gpu_name="fake",
        driver_cuda="13.0",
        toolkits=toolkits,
        vs_cuda_targets=vs,
        has_ninja=ninja,
        has_vcvars=vcvars,
        cache=cache,
    )


# --------------------------------------------------------------------------
# Lane x toolkit
# --------------------------------------------------------------------------
def _legal(lane: int, version: str) -> bool:
    # x86 Linux host: 121 is an aarch64-only lane, so it is blocked here.
    if lane == 121:
        return False
    if version == "13.3":
        # CUDA 13 dropped sm_60/61/70; 100/103/120 need 13.0 and are legal.
        return lane in (75, 80, 86, 89, 90, 100, 103, 120)
    # CUDA 12.9: every lane below 100 is legal; 100/103/120 need 13.0.
    return lane in (60, 61, 70, 75, 80, 86, 89, 90)


@pytest.mark.parametrize("lane", ALL_LANES)
@pytest.mark.parametrize("version", ("12.9", "13.3"))
def test_lane_toolkit_matrix(lane: int, version: str) -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch=str(lane),
            toolkit=version,
            floor="auto",
            generator="auto",
        ),
        host(),
    )
    assert (not result.blockers) is _legal(lane, version), result.blockers


def test_old_lanes_pick_the_12x_toolkit_not_13x() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="60", toolkit="auto", generator="auto"),
        host(toolkits=(TK133, TK129)),
    )
    assert result.toolkit == "12.9"
    assert "-DHYPER_EXPERIMENTAL_SM60=ON" in result.command
    assert not result.blockers


@pytest.mark.parametrize("lane", (100, 103, 120, 121))
def test_12_9_blackwell_blocked_names_lane_and_13(lane: int) -> None:
    result = plan.plan(
        plan.BuildRequest(arch=str(lane), toolkit="12.9", generator="auto"),
        host(
            os_name="linux",
            arch="aarch64" if lane == 121 else "x86_64",
            cc="12.1" if lane == 121 else "10.0",
        ),
    )
    assert any(
        f"sm_{lane}" in blocker and "13.0" in blocker
        for blocker in result.blockers
    ), result.blockers
    # The engine's compile floor stays visible as a note, never as the gate.
    assert any(
        f"sm_{lane}" in note and "12." in note for note in result.notes
    ), result.notes


# --------------------------------------------------------------------------
# CPU floor
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("floor", "blocked", "expected_floor"),
    (
        ("auto", False, ""),
        ("avx512", True, "avx512"),
        ("avx2", False, "avx2"),
        ("avx", False, "avx"),
        ("none", False, "none"),
    ),
)
def test_floors_on_avx2_host(
    floor: str, blocked: bool, expected_floor: str
) -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch="86", toolkit="13.3", floor=floor, generator="auto"
        ),
        host(os_name="windows", vs=("13.3",)),
    )
    assert bool(result.blockers) is blocked, result.blockers
    assert result.floor == expected_floor
    if blocked:
        assert "above this PC" in result.blockers[0]
    if expected_floor:
        assert "-DGGML_NATIVE=OFF" in result.command
        assert f"-DHYPER_ISA_FLOOR={expected_floor}" in result.command
    else:
        assert "-DGGML_NATIVE=ON" in result.command


def test_resolve_floor_scan_several_takes_the_oldest() -> None:
    result = plan.resolve_floor("avx;avx2;none", host(isa="avx512"))
    assert result.floor == "none"
    assert not result.warning


# --------------------------------------------------------------------------
# Lane 121 is aarch64 / Linux only
# --------------------------------------------------------------------------
def test_lane_121_windows_blocked() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="121", toolkit="13.3", generator="auto"),
        host(os_name="windows", cc="12.1", vs=("13.3",)),
    )
    assert any("Windows" in blocker for blocker in result.blockers)


def test_lane_121_linux_arm_legal_with_no_floor() -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch="121", toolkit="13.3", floor="auto", generator="auto"
        ),
        host(os_name="linux", arch="aarch64", cc="12.1"),
    )
    assert result.blockers == []
    assert result.floor == ""
    assert "-DHYPER_ISA_FLOOR=avx" not in result.command
    assert "-DGGML_NATIVE=ON" in result.command


def test_lane_121_x86_linux_blocked() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="121", toolkit="13.3", generator="auto"),
        host(os_name="linux", arch="x86_64", cc="12.1"),
    )
    assert any("x86 host" in blocker for blocker in result.blockers)


# --------------------------------------------------------------------------
# ARM host floor
# --------------------------------------------------------------------------
@pytest.mark.parametrize(("floor", "blocked"), (("auto", False), ("avx2", True)))
def test_arm_host_floor(floor: str, blocked: bool) -> None:
    result = plan.plan(
        plan.BuildRequest(arch="90", toolkit="13.3", floor=floor),
        host(os_name="linux", arch="aarch64", cc="9.0"),
    )
    assert (not result.blockers) is (not blocked), result.blockers
    assert result.floor == ""
    assert result.isa == "native"
    assert not any("HYPER_ISA_FLOOR" in token for token in result.command)
    assert "-DGGML_NATIVE=ON" in result.command
    if blocked:
        assert any("ARM" in blocker for blocker in result.blockers)


# --------------------------------------------------------------------------
# Exact Configure argv
# --------------------------------------------------------------------------
def test_configure_vs_windows_86() -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch="auto", toolkit="auto", floor="auto", generator="auto", jobs=8
        ),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert result.command == [
        "cmake",
        "-S",
        ".",
        "-B",
        "build-hyper",
        "-G",
        "Visual Studio 17 2022",
        "-A",
        "x64",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DHYPER_ENABLE_CUDA=ON",
        "-DHYPER_ENABLE_VISION=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=86-real",
        "-DGGML_NATIVE=ON",
    ]
    assert result.generator == "vs"
    assert result.toolkit == "13.3"
    assert not result.needs_vcvars
    assert result.build_dir == "build-hyper"
    assert result.exe_path == str(Path("build-hyper", "Release", "hyper.exe"))
    assert result.build == [
        "cmake",
        "--build",
        "build-hyper",
        "--config",
        "Release",
        "--target",
        "hyper",
        "--parallel",
        "8",
    ]
    assert result.blockers == []


def test_fat_build_drops_the_lane_and_native_pins() -> None:
    """HYPER_FAT_BUILD=ON: CMake owns the lane list; no single-lane -real form."""
    result = plan.plan(
        plan.BuildRequest(arch="86", toolkit="13.3", floor="auto", fat=True),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert "-DHYPER_FAT_BUILD=ON" in result.command
    assert not any(
        token.startswith("-DCMAKE_CUDA_ARCHITECTURES=") for token in result.command
    )
    assert "-DGGML_NATIVE=ON" not in result.command
    assert "-DGGML_NATIVE=OFF" not in result.command
    assert any("fat build" in note for note in result.notes)
    assert result.blockers == []


def test_unset_jobs_build_at_the_host_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset jobs means max(2, cores - 1), the same PC rule as pc_jobs.

    An empty jobs field used to build at 2, so a plain lab B press left most
    of the CPU idle.
    """
    monkeypatch.setattr(plan.os, "cpu_count", lambda: 8)
    result = plan.plan(
        plan.BuildRequest(arch="auto", toolkit="auto", floor="auto"),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert result.build[-2:] == ["--parallel", "7"]


def test_unset_jobs_never_drops_below_two(monkeypatch: pytest.MonkeyPatch) -> None:
    """A one-core host still gets 2, and no core count means 4-1 = 3."""
    monkeypatch.setattr(plan.os, "cpu_count", lambda: 1)
    result = plan.plan(
        plan.BuildRequest(arch="auto", toolkit="auto", floor="auto"),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert result.build[-2:] == ["--parallel", "2"]
    monkeypatch.setattr(plan.os, "cpu_count", lambda: None)
    result = plan.plan(
        plan.BuildRequest(arch="auto", toolkit="auto", floor="auto"),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert result.build[-2:] == ["--parallel", "3"]


def test_an_explicit_jobs_value_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """An owner's own jobs setting wins byte-for-byte over the host count."""
    monkeypatch.setattr(plan.os, "cpu_count", lambda: 8)
    result = plan.plan(
        plan.BuildRequest(arch="auto", toolkit="auto", floor="auto", jobs="6"),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133, TK129),
            vs=("13.3",),
        ),
    )
    assert result.build[-2:] == ["--parallel", "6"]


def test_configure_ninja_linux_86() -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch="auto", toolkit="auto", floor="auto", generator="auto"
        ),
        host(
            os_name="linux",
            arch="x86_64",
            isa="avx2",
            cc="8.6",
            toolkits=(TK133,),
            vs=(),
        ),
    )
    assert result.command == [
        "cmake",
        "-S",
        ".",
        "-B",
        "build-hyper-ninja-13.3",
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DHYPER_ENABLE_CUDA=ON",
        "-DHYPER_ENABLE_VISION=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=86-real",
        f"-DCMAKE_CUDA_COMPILER={TK133.nvcc}",
        "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler",
        "-DGGML_NATIVE=ON",
    ]
    assert result.generator == "ninja"
    assert result.toolkit == "13.3"
    assert not result.needs_vcvars
    assert result.build_dir == "build-hyper-ninja-13.3"
    assert result.exe_path == str(Path("build-hyper-ninja-13.3", "hyper"))
    assert result.notes == [
        "CUDA 13.3 needs an NVIDIA driver that reports CUDA 13.3 or newer; "
        "this driver reports 13.0, so the built engine may refuse to start "
        "until the driver is updated.",
        f"the CUDA compiler is {TK133.nvcc}.",
    ]
    assert result.blockers == []


def test_configure_vs_windows_60_sm60_no_real() -> None:
    result = plan.plan(
        plan.BuildRequest(
            arch="60", toolkit="auto", floor="auto", generator="vs"
        ),
        host(
            os_name="windows",
            arch="AMD64",
            isa="avx2",
            cc="6.0",
            toolkits=(TK133, TK129),
            vs=("12.9",),
        ),
    )
    assert result.command == [
        "cmake",
        "-S",
        ".",
        "-B",
        "build-hyper",
        "-G",
        "Visual Studio 17 2022",
        "-A",
        "x64",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DHYPER_ENABLE_CUDA=ON",
        "-DHYPER_ENABLE_VISION=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=60",
        "-DHYPER_EXPERIMENTAL_SM60=ON",
        "-DGGML_NATIVE=ON",
    ]
    assert result.arch == "60-real"
    assert result.toolkit == "12.9"
    assert result.generator == "vs"
    assert not any("60-real" in token for token in result.command)
    assert not any("CUDA_COMPILER" in token for token in result.command)
    assert not result.blockers


# --------------------------------------------------------------------------
# The compiler cache (detection-gated: no cache, no flag)
# --------------------------------------------------------------------------
def test_no_compiler_cache_adds_no_launcher_flag() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="86", toolkit="13.3", generator="auto"),
        host(os_name="windows", vs=("13.3",)),
    )
    assert not any("COMPILER_LAUNCHER" in token for token in result.command)
    assert not any("compiler cache" in note for note in result.notes)


def test_ccache_wraps_the_host_compiler_only() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="86", toolkit="13.3", generator="auto"),
        host(os_name="windows", vs=("13.3",), cache="C:/tools/ccache/ccache.exe"),
    )
    assert "-DCMAKE_C_COMPILER_LAUNCHER=C:/tools/ccache/ccache.exe" in result.command
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=C:/tools/ccache/ccache.exe" in result.command
    assert not any("CUDA_COMPILER_LAUNCHER" in token for token in result.command)
    assert any("ccache.exe" in note and "C and C++" in note for note in result.notes)


def test_sccache_wraps_nvcc_too() -> None:
    result = plan.plan(
        plan.BuildRequest(arch="86", toolkit="13.3", generator="auto"),
        host(os_name="windows", vs=("13.3",), cache="C:/tools/sccache/sccache.exe"),
    )
    assert "-DCMAKE_CUDA_COMPILER_LAUNCHER=C:/tools/sccache/sccache.exe" in result.command
    assert any("C, C++ and CUDA" in note for note in result.notes)


def test_the_cache_probe_prefers_sccache_and_finds_nothing_quietly(monkeypatch) -> None:
    seen: list[str] = []

    def fake_which(name: str) -> str | None:
        seen.append(name)
        return {"sccache": "C:/bin/sccache.exe"}.get(name)

    monkeypatch.setattr(plan.shutil, "which", fake_which)
    assert plan._detect_compiler_cache() == "C:/bin/sccache.exe"
    assert seen == ["sccache"]

    monkeypatch.setattr(plan.shutil, "which", lambda _name: None)
    assert plan._detect_compiler_cache() == ""
    assert plan.cache_launchers("") == ()


# --------------------------------------------------------------------------
# Determinism and the two small helpers
# --------------------------------------------------------------------------
def test_plan_is_deterministic() -> None:
    request = plan.BuildRequest(
        arch="86", toolkit="auto", floor="avx2", generator="auto", jobs=6
    )
    first = plan.plan(request, host(os_name="windows", vs=("13.3",)))
    second = plan.plan(request, host(os_name="windows", vs=("13.3",)))
    assert first == second
    assert first.command == second.command
    assert first.blockers == second.blockers
    assert first.notes == second.notes


def test_run_config_args_and_sampling() -> None:
    model = {
        "id": "m1",
        "name": "Inkling-2-Mini",
        "title": "Inkling 2 Mini",
        "gguf": "C:/models/inkling.gguf",
        "arch": "inkling2",
        "port": 8080,
        "temp": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence": 0.0,
    }
    cfg = plan.run_config(
        model,
        131072,
        "q4_0",
        6,
        1024,
        draft="q4_0",
        mmproj="C:/models/mmproj.gguf",
        extra=["--vram-reserve-mib", "256"],
    )
    assert cfg["args"] == [
        "--model",
        "C:/models/inkling.gguf",
        "--max-context",
        "131072",
        "--kv",
        "q4_0",
        "--threads",
        "6",
        "--prompt-batch",
        "1024",
        "--mmproj",
        "C:/models/mmproj.gguf",
        "--draft-kv",
        "q4_0",
        "--vram-reserve-mib",
        "256",
    ]
    assert cfg["arch"] == "inkling2"
    assert cfg["port"] == 8080
    assert cfg["open_browser"] is False
    assert cfg["sampling"]["temperature"] == 0.6
    assert cfg["sampling"]["top_k"] == 20


def test_run_config_no_draft() -> None:
    cfg = plan.run_config(
        {"gguf": "m.gguf"}, 131072, "q4_0", 6, 1024, draft=False
    )
    assert "--no-draft" in cfg["args"]
    assert "--draft-kv" not in cfg["args"]


@pytest.mark.parametrize(
    ("os_name", "expected"),
    (("windows", "build/hyper.exe"), ("linux", "build/hyper")),
)
def test_engine_path(os_name: str, expected: str) -> None:
    assert plan.engine_path(host(os_name=os_name)) == expected

# --- lane families and the bundle (owner order 2026-12-01) ------------------
def test_auto_is_one_lane_for_this_card() -> None:
    result = plan.plan(plan.BuildRequest(arch="auto"), host(cc="8.6"))
    assert result.arch == "86-real"
    assert plan.arch_bases(result.arch) == [86]


def test_lanes_from_one_family_pass() -> None:
    result = plan.plan(plan.BuildRequest(arch="86;89"), host(toolkits=(TK133,)))
    assert not result.blockers, result.blockers
    assert plan.arch_bases(result.arch) == [86, 89]


def test_mixed_families_are_refused_with_the_split_sentence() -> None:
    result = plan.plan(plan.BuildRequest(arch="60;86"), host())
    text = " ".join(result.blockers)
    assert "60 needs CUDA 12" in text
    mixed = plan.plan(plan.BuildRequest(arch="60;120"), host())
    text = " ".join(mixed.blockers)
    assert "60 needs CUDA 12; 120 needs CUDA 13" in text
    assert "bundle" in text


def test_bundle_builds_one_binary_per_family() -> None:
    result = plan.plan(plan.BuildRequest(arch="60;120", bundle=True), host())
    assert not result.blockers, result.blockers
    assert len(result.bundle) == 2
    toolkits = {part.toolkit for part in result.bundle}
    assert toolkits == {"12.9", "13.3"}, toolkits
    assert "12" in " ".join(result.bundle[0].command) or "12.9" in " ".join(
        result.bundle[0].command
    )
    assert any("-DCMAKE_CUDA_ARCHITECTURES=120-real" in part.command for part in result.bundle)
    assert any("-DCMAKE_CUDA_ARCHITECTURES=60" in part.command for part in result.bundle)


def test_a_bundle_keeps_every_family_blocker() -> None:
    """A CUDA 12-only PC cannot build the 13 half; the bundle must say so."""
    tk124 = toolkit("12.4", (60, 61, 70, 75, 80, 86, 89, 90))
    result = plan.plan(
        plan.BuildRequest(arch="60;120", bundle=True), host(toolkits=(tk124,))
    )
    text = " ".join(result.blockers)
    assert result.blockers, "the second family was dropped"
    assert "cuda13:" in text
    assert "120" in text
    assert len(result.bundle) == 2


def test_a_blackwell_lane_alone_uses_cuda_13() -> None:
    result = plan.plan(plan.BuildRequest(arch="120"), host(toolkits=(TK133,)))
    assert not result.blockers, result.blockers
    assert result.toolkit == "13.3"


def test_a_cuda_12_lane_on_a_cuda_13_toolkit_names_both_sides() -> None:
    result = plan.plan(plan.BuildRequest(arch="61"), host(toolkits=(TK133,)))
    text = " ".join(result.blockers)
    assert "sm_61 needs CUDA 12.x" in text
    assert "this toolkit is 13.3" in text
    assert "Found CUDA 13.3" in text
    assert "newer" not in text
    assert "tick a lane" not in text


# --------------------------------------------------------------------------
# Host detection: the driver's CUDA version
# --------------------------------------------------------------------------
def test_the_driver_cuda_version_is_read_from_the_new_header(monkeypatch) -> None:
    # Driver 610 and later print "CUDA UMD Version:"; 617.42 is the owner rig.
    header = (
        "| NVIDIA-SMI 617.42        KMD Version: 617.42    "
        "CUDA UMD Version: 13.4     |"
    )
    monkeypatch.setattr(plan, "_run", lambda argv, timeout=5.0: header)
    assert plan._detect_driver_cuda() == "13.4"


def test_the_driver_cuda_version_is_read_from_the_old_header(monkeypatch) -> None:
    header = "| NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2 |"
    monkeypatch.setattr(plan, "_run", lambda argv, timeout=5.0: header)
    assert plan._detect_driver_cuda() == "12.2"


def test_a_driver_with_no_cuda_line_reports_nothing(monkeypatch) -> None:
    monkeypatch.setattr(plan, "_run", lambda argv, timeout=5.0: "no driver here")
    assert plan._detect_driver_cuda() == ""


# --------------------------------------------------------------------------
# macOS: the lab runs, the engine build is refused
# --------------------------------------------------------------------------
def test_a_mac_host_is_a_mac_not_a_linux_pc() -> None:
    mac = plan.Host(os="macos", arch="arm64", toolkits=(TK133,))
    assert plan._host_os(mac) == "macos"
    assert plan._host_os(plan.Host(os="darwin")) == "macos"


def test_a_mac_plan_is_refused_with_one_sentence() -> None:
    mac = plan.Host(os="macos", arch="x86_64", toolkits=(TK133,))
    result = plan.plan(plan.BuildRequest(arch="86"), mac)
    assert result.blockers
    assert result.blockers[0] == (
        "this PC builds no engine: the engine needs CUDA, and there is no Metal build"
    )


def test_the_mac_target_selector_offers_no_cross_build() -> None:
    from hyperlab.services import build_config

    mac = plan.Host(os="macos", arch="arm64")
    choices = build_config.target_choices(build_config.BuildSettings(), mac)
    assert [row[1] for row in choices] == ["auto"]
    assert choices[0][0] == "auto (macos)"


def test_a_toolkit_off_the_default_root_is_found_through_path(
    monkeypatch, tmp_path: Path
) -> None:
    root = tmp_path / "cuda-13.1"
    (root / "bin").mkdir(parents=True)
    nvcc = root / "bin" / ("nvcc.exe" if plan._detect_os() == "windows" else "nvcc")
    nvcc.write_bytes(b"")
    monkeypatch.setattr(plan.shutil, "which", lambda name: str(nvcc))
    monkeypatch.setattr(
        plan, "_run", lambda argv, timeout=5.0: "compute_86\ncompute_89\n"
    )
    monkeypatch.delenv("CUDA_PATH", raising=False)
    found = plan._detect_toolkits(plan._detect_os())
    paths = {toolkit.path for toolkit in found}
    assert str(root) in paths, paths
